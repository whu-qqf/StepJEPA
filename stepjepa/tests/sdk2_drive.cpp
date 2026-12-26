// Pure in-memory test. No ChannelFactory or robot endpoints.
#include "drive.hpp"
#include <iostream>
using namespace sj;

template<class F> void reject(F f, const char* expected) {
    try { f(); } catch (const std::runtime_error& e) {
        require(std::string(e.what()) == expected, e.what());
        return;
    }
    throw std::runtime_error("fault accepted");
}

std::array<float, 3> axes(const std::string& request) {
    std::istringstream in(request);
    std::string tag;
    uint64_t id;
    int phase;
    float lx, ly, rx;
    in >> tag >> id >> phase >> lx >> ly >> rx;
    require(bool(in) && tag == "REQ" && phase == Drive::POLICY, "bad recovery request");
    return {lx, ly, rx};
}

int main() try {
    std::string line;
    require(bool(std::getline(std::cin, line)), "supply synthetic profile");
    Profile p = Profile::parse(line);
    {
        std::istringstream in(line);
        std::ostringstream out;
        std::string token;
        for (int i = 0; in >> token; ++i) {
            if (i) out << ' ';
            out << (i == 7 ? "0" : token);
        }
        Profile unlimited = Profile::parse(out.str());
        require(unlimited.duration == 0, "unlimited profile rejected");
    }
    reject([] { Profile::parse("G1PR1"); }, "bad rig profile");
    Drive d(p);
    int64_t t = 1000*ms;

    // WAIT must not require a remote message before the operator starts pressing
    // keys, and event-driven gaps between remote packets are normal while idle.
    {
        Drive wait(p);
        State ws{};
        ws.mode_machine(p.machine);
        ws.imu_state().quaternion()[0] = 1;
        for (size_t i = 0; i < 29; ++i) ws.motor_state()[i].q(p.joints[i].nominal);
        wait.owner(t, 0, "");
        ws.tick(1);
        ws.crc(crc(ws));
        wait.state(t, ws);
        require(wait.ready(), "state and mode should be ready before remote");
        Pad event_pad{};
        event_pad.keys(L1);
        wait.remote(t, event_pad);
        event_pad.keys(0);
        wait.remote(t + 1000*ms, event_pad);
    }

    // A relaxed hanging pose may enter alignment when measured joint speed is
    // low. The GRU base-velocity check belongs after the stand phase, not here.
    {
        Drive relaxed(p);
        State ls{};
        ls.mode_machine(p.machine);
        ls.imu_state().quaternion()[0] = 1;
        bool far = false;
        for (size_t i = 0; i < 29; ++i) {
            const auto& j = p.joints[i];
            float q = j.nominal;
            if (!far && j.nominal + j.error + .01f < j.hi) {
                q += j.error + .01f;
                far = true;
            }
            ls.motor_state()[i].q(q);
        }
        require(far, "test pose is not far from nominal");
        ls.tick(1);
        ls.crc(crc(ls));
        Pad rp{};
        relaxed.owner(t, 0, "");
        relaxed.state(t, ls);
        rp.keys(L1|A);
        relaxed.remote(t, rp);
        relaxed.request(t);
        relaxed.reply(t, "OK 1");
        rp.keys(0);
        relaxed.remote(t, rp);
        rp.keys(L1);
        relaxed.remote(t, rp);
        rp.keys(L1|A);
        relaxed.remote(t, rp);
        require(relaxed.phase() == Drive::ALIGN, "relaxed pose could not align");

        auto moving = ls;
        moving.motor_state()[0].dq(.301f);
        moving.tick(ls.tick() + 1);
        moving.crc(crc(moving));
        Drive blocked(p);
        blocked.owner(t, 0, "");
        blocked.state(t, moving);
        rp.keys(L1|A);
        blocked.remote(t, rp);
        blocked.request(t);
        blocked.reply(t, "OK 1");
        rp.keys(0);
        blocked.remote(t, rp);
        rp.keys(L1);
        blocked.remote(t, rp);
        rp.keys(L1|A);
        reject([&]{ blocked.remote(t, rp); }, "not at rest");
    }

    State s{};
    s.mode_machine(p.machine);
    s.imu_state().quaternion()[0] = 1;
    for (size_t i = 0; i < 29; ++i) s.motor_state()[i].q(p.joints[i].nominal);
    Pad pad{};
    reject([&]{ d.owner(t, 1, ""); }, "motion service active or CheckMode failed");
    reject([&]{ d.owner(t, 0, "sport"); }, "motion service active or CheckMode failed");
    auto state = [&] { s.tick(s.tick()+1); s.crc(crc(s)); d.state(t,s); };
    auto buttons = [&](unsigned keys) { pad.keys(keys); d.remote(t,pad); };
    d.owner(t, 0, "");
    state();
    buttons(L1|A);
    d.request(t);
    reject([&]{d.reply(t,"OK 9");}, "policy sequence");
    reject([&]{d.reply(t + POLICY_TIMEOUT + ms,"OK 1");}, "late policy");
    d.reply(t, "OK 1");
    buttons(L1);
    buttons(L1|A);
    require(!d.tick(t), "armed with buttons held at boot");
    buttons(0);
    buttons(L1);
    buttons(L1|A);
    require(d.phase()==Drive::ALIGN, "alignment missing");
    buttons(0);  // Release L1 after arming: controls are latched.
    int seq=1;
    for (int i=0; i<=1500; ++i) {
        if (!(i%10)) {
            d.owner(t, 0, "");
            d.request(t);
            d.reply(t, "OK "+std::to_string(++seq));
        }
        state();
        auto cmd = d.tick(t).value();
        require(cmd.mode_machine()==s.mode_machine() && !cmd.mode_pr() && cmd.crc()==crc(cmd), "HG packet");
        for (size_t j=0; j<35; ++j) {
            auto& m=cmd.motor_cmd()[j];
            require(m.mode()==(j<29) && m.dq()==0 && m.tau()==0, "slot or feedforward");
            if (!i) require(m.kp()==0 && m.kd()==0, "initial gain");
            if (i==1500 && j<29) require(m.kp()==p.joints[j].kp && m.kd()==p.joints[j].kd, "gain ramp");
        }
        t+=2*ms;
    }
    require(d.phase()==Drive::HOLD, "no hold");
    {
        auto early = d;
        State es = s;
        const float limit = p.allow_policy ? p.joints[0].error : p.settle;
        es.motor_state()[0].q(p.joints[0].nominal + limit + .01f);
        es.tick(s.tick() + 1);
        es.crc(crc(es));
        Pad xp{};
        xp.keys(L1|X);
        early.owner(t, 0, "");
        early.state(t, es);
        early.remote(t, xp);
        require(early.phase()==Drive::HOLD, "unsettled X switched state");
        if (p.allow_policy == 1) {
            early.request(t);
            early.reply(t, "OK " + std::to_string(seq + 1));
            require(early.phase()==Drive::HOLD, "unsettled single X queued policy");
        }
        if (p.allow_policy == 2) {
            auto envelope = d;
            State inside = s;
            inside.motor_state()[0].q(p.joints[0].nominal + p.settle + .01f);
            inside.tick(s.tick() + 1);
            inside.crc(crc(inside));
            Pad l1{};
            l1.keys(L1);
            envelope.owner(t, 0, "");
            envelope.state(t, inside);
            envelope.remote(t, l1);
            envelope.remote(t, xp);
            require(envelope.phase()==Drive::STAND, "stand envelope rejected");
        }
    }
    // A policy step may take 45 ms (<55 ms deadline) while the sender keeps
    // publishing the previous target. Freshness is measured from response
    // completion once the next cycle begins.
    {
        auto slow = d;
        State ss = s;
        auto advance = [&](int64_t at) {
            ss.tick(ss.tick() + 1);
            ss.crc(crc(ss));
            slow.state(at, ss);
        };
        slow.owner(t, 0, "");
        advance(t);
        slow.request(t);
        for (int dt = 0; dt <= 44; dt += 2) {
            if (dt) advance(t + dt*ms);
            slow.owner(t + dt*ms, 0, "");
            require(slow.tick(t + dt*ms).has_value(), "slow response rejected");
        }
        slow.reply(t + 45*ms, "OK " + std::to_string(seq + 1));
        slow.request(t + 45*ms);
        for (int dt = 47; dt <= 65; dt += 2) {
            advance(t + dt*ms);
            slow.owner(t + dt*ms, 0, "");
            require(slow.tick(t + dt*ms).has_value(), "slow response rejected");
        }
    }
    buttons(L1);
    buttons(L1|X);
    if (!p.allow_policy) {
        require(d.phase()==Drive::HOLD, "policy enabled in hold-only session");
        return 0;
    }
    if (p.allow_policy==2) {
        require(d.phase()==Drive::STAND, "stand skipped");
        buttons(L1);
        buttons(L1|X);
        require(d.phase()==Drive::STAND, "premature walk");
        {
            // Hiking stand uses Instinct's torque budget instead of StepJEPA's
            // measured-relative walking envelope, so the waist can resist a
            // larger torso deflection.
            auto stiff = d;
            State ss = s;
            auto refresh = [&](int64_t at) {
                auto request = stiff.request(at);
                std::istringstream in(request);
                std::string tag;
                uint64_t id = 0;
                in >> tag >> id;
                require(bool(in) && tag == "REQ", "bad stand request");
                std::ostringstream reply;
                reply << "OK " << id;
                for (size_t j = 0; j < 29; ++j)
                    reply << ' ' << (j == 14 ? p.joints[j].nominal - .45f : p.joints[j].nominal);
                stiff.reply(at, reply.str());
            };
            refresh(t);
            float waist_pitch = 0;
            for (int k = 1; k <= 36; ++k) {
                ss.tick(ss.tick() + 1);
                ss.crc(crc(ss));
                const int64_t at = t + k*2*ms;
                stiff.owner(at, 0, "");
                stiff.state(at, ss);
                if (k % 5 == 0) refresh(at);
                auto cmd = stiff.tick(at);
                require(cmd.has_value(), "stand torque tick failed");
                waist_pitch = cmd->motor_cmd()[14].q();
            }
            require(waist_pitch < -.30f, "stand torque envelope still clamped");
        }
        {
            auto recover = d;
            State over = s;
            over.motor_state()[0].q(p.joints[0].hi + .01f);
            over.tick(s.tick() + 1);
            over.crc(crc(over));
            recover.owner(t, 0, "");
            recover.state(t, over);
            require(recover.phase()==Drive::STAND, "small limit lost stand");

            auto hard = d;
            State far = s;
            far.motor_state()[0].q(p.joints[0].hi + RECOVERY_MARGIN + .01f);
            far.tick(s.tick() + 1);
            far.crc(crc(far));
            hard.owner(t, 0, "");
            reject([&]{hard.state(t, far);}, "measured joint limit");
        }
        {
            auto fresh = d;
            Pad move{};
            move.ly(.64f);
            fresh.remote(t, move);
            auto stale = fresh;
            auto parse = [](const std::string& request) {
                std::istringstream in(request);
                std::string tag;
                uint64_t id;
                int phase;
                float lx, ly, rx;
                in >> tag >> id >> phase >> lx >> ly >> rx;
                require(bool(in) && tag == "REQ", "bad request format");
                return std::array<float, 3>{lx, ly, rx};
            };
            auto current = parse(fresh.request(t + 20*ms));
            require(current[1] > .6f && current[0] == 0 && current[2] == 0,
                    "fresh stick command dropped");
            auto expired = parse(stale.request(t + 200*ms));
            require(expired[0] == 0 && expired[1] == 0 && expired[2] == 0,
                    "stale stick command retained");
        }
        {
            // A alone also returns a walking policy to the active stand policy.
            auto walk = d;
            State ws = s;
            const int64_t at = t + 1500*ms;
            for (int64_t tm = t; tm <= at; tm += 10*ms) {
                ws.tick(ws.tick() + 1);
                ws.crc(crc(ws));
                walk.owner(tm, 0, "");
                walk.state(tm, ws);
            }
            auto parse_id = [](const std::string& request) {
                std::istringstream in(request);
                std::string tag;
                uint64_t id;
                int phase;
                in >> tag >> id >> phase;
                require(bool(in) && tag == "REQ" && phase == Drive::STAND,
                        "bad stand request");
                return id;
            };
            auto ready_reply = [&](uint64_t id) {
                std::ostringstream out;
                out << "READY " << id;
                for (size_t i = 0; i < 29; ++i) out << ' ' << p.joints[i].nominal;
                return out.str();
            };
            auto request = walk.request(at);
            walk.reply(at, ready_reply(parse_id(request)));
            Pad l1{};
            l1.keys(L1);
            walk.remote(at, l1);
            Pad xp{};
            xp.keys(L1|X);
            walk.remote(at, xp);
            request = walk.request(at);
            walk.reply(at, ready_reply(parse_id(request)));
            require(walk.phase() == Drive::POLICY, "dual policy did not enter walk");
            Pad idle{};
            walk.remote(at, idle);
            Pad a{};
            a.keys(A);
            walk.remote(at, a);
            require(walk.phase() == Drive::STAND, "bare A did not return to stand");
        }
    } else {
        require(d.phase()==Drive::HOLD, "unauthorized entry");
        d.request(t);
        d.reply(t, "OK " + std::to_string(++seq));
        require(d.phase()==Drive::POLICY, "no StepJEPA policy");
        {
            // Reproduce the 7058 -> in-flight 7059 -> zero 7060 ordering.
            auto drive = d;
            State sample = s;
            auto feedback = [&](int dt, bool fast) {
                sample.motor_state()[3].dq(fast ? -p.joints[3].speed-.206f : 0);
                sample.tick(sample.tick()+1);
                sample.crc(crc(sample));
                drive.owner(t+dt*ms, 0, "");
                drive.state(t+dt*ms, sample);
            };
            auto packet = [&](int id, float offset, bool saturated=false) {
                std::ostringstream out;
                out << "OK " << id << std::setprecision(9);
                for (int j=0; j<29; ++j)
                    out << ' ' << (saturated && j == 0 ? p.joints[j].hi :
                                   p.joints[j].nominal + (j == 3 ? offset : 0));
                return out.str();
            };
            Pad move{};
            move.ly(.9f);
            drive.remote(t, move);
            require(axes(drive.request(t))[1] > 0, "expected walking request");
            feedback(2, true);
            require(drive.recovery_state() == Drive::Recovery::Protective, "no protective state");
            auto bad = drive;
            reject([&]{ bad.reply(t+4*ms, "OK "+std::to_string(seq+1)+" 999"); }, "target limit");
            reject([&]{ bad.reply(t+POLICY_TIMEOUT, packet(seq+1,.2f)); }, "late policy");
            // New feedback supersedes the excursion before the next servo tick.
            feedback(3, false);
            drive.reply(t+4*ms, packet(seq+1,.2f));
            DriveSample frame{};
            drive.tick(t+4*ms, &frame);
            require(!drive.waiting() && frame.zero_latched && frame.reply_seq == uint64_t(seq) &&
                    frame.requested[3] == p.joints[3].nominal, "stale goal accepted");
            auto req = drive.request(t+6*ms);
            require(axes(req)[1] == 0 && req.find(" DROP "+std::to_string(seq+1)) != std::string::npos,
                    "missing rollback");
            drive.reply(t+8*ms, packet(seq+2,.1f));
            drive.tick(t+8*ms, &frame);
            require(frame.reply_seq == uint64_t(seq+2) &&
                    frame.requested[3] > p.joints[3].nominal, "fresh zero goal rejected");
            auto saturated = drive;
            for (int dt=10; dt<=1100; dt+=10) {
                feedback(dt, dt<=520);
                auto high = sample;
                high.motor_state()[3].dq(.4f);
                high.crc(crc(high));
                saturated.owner(t+dt*ms, 0, "");
                saturated.state(t+dt*ms, high);
                if (dt%20) continue;
                const int id = seq+2+dt/20;
                auto next = drive.request(t+dt*ms);
                require(axes(next)[1] == 0 && next.find("DROP") == std::string::npos,
                        "zero lock or rollback count");
                drive.reply(t+dt*ms, packet(id,0));
                saturated.request(t+dt*ms);
                saturated.reply(t+dt*ms, packet(id,0,true));
            }
            require(saturated.recovery_state() == Drive::Recovery::Blocked, "saturation unguarded");
            Pad l1{}, x{};
            l1.keys(L1);
            x.keys(L1|X);
            drive.remote(t+1101*ms, l1);
            drive.remote(t+1102*ms, x);
            drive.remote(t+1103*ms, move);
            require(drive.recovery_state() == Drive::Recovery::Blocked &&
                    axes(drive.request(t+1104*ms))[1] == 0, "failed recovery resumed");
            reject([&]{ drive.tick(t+1160*ms); }, "policy timeout");
        }
        {
            // Single-policy StepJEPA also uses the joint torque budget rather
            // than the measured-relative tracking envelope, so waist/ankle
            // corrections have
            // real authority while remaining torque-limited.
            auto stiff = d;
            State ss = s;
            auto refresh = [&](int64_t at) {
                auto request = stiff.request(at);
                std::istringstream in(request);
                std::string tag;
                uint64_t id = 0;
                in >> tag >> id;
                require(bool(in) && tag == "REQ", "bad single policy request");
                std::ostringstream reply;
                reply << "OK " << id;
                for (size_t j = 0; j < 29; ++j)
                    reply << ' ' << (j == 13 ? p.joints[j].nominal - .35f : p.joints[j].nominal);
                stiff.reply(at, reply.str());
            };
            refresh(t);
            float waist_roll = 0;
            ss.motor_state()[13].tau_est(-1.5f);
            for (int k = 1; k <= 36; ++k) {
                ss.tick(ss.tick() + 1);
                ss.crc(crc(ss));
                const int64_t at = t + k*2*ms;
                stiff.owner(at, 0, "");
                stiff.state(at, ss);
                if (k % 5 == 0) refresh(at);
                DriveSample sample{};
                auto reference = stiff;
                const auto expected = reference.tick(at);
                auto cmd = stiff.tick(at, &sample);
                require(cmd.has_value(), "single torque tick failed");
                waist_roll = cmd->motor_cmd()[13].q();
                require(expected && cmd->crc() == expected->crc(), "trace changed command");
                require(sample.phase == Drive::POLICY && sample.feedback_ns == at &&
                        sample.target[13] == waist_roll && sample.tau_est[13] == -1.5f &&
                        sample.kp[13] == cmd->motor_cmd()[13].kp() &&
                        sample.kd[13] == cmd->motor_cmd()[13].kd(), "bad waist trace");
                if (k == 1) {
                    require(sample.before_rate[13] < sample.before_effort[13], "missing slew trace");
                    DriveSample held{};
                    auto waiting = stiff;
                    waiting.request(at);
                    waiting.tick(at + ms, &held);
                    require(held.reply_seq == sample.reply_seq, "trace attributed pending reply");
                }
            }
            require(waist_roll < -.30f, "single StepJEPA torque envelope still clamped");
        }
        {
            // Legs also use the full torque budget in single-policy mode.
            auto leg = d;
            State ss = s;
            auto refresh = [&](int64_t at) {
                auto request = leg.request(at);
                std::istringstream in(request);
                std::string tag;
                uint64_t id = 0;
                in >> tag >> id;
                require(bool(in) && tag == "REQ", "bad leg request");
                std::ostringstream reply;
                reply << "OK " << id;
                for (size_t j = 0; j < 29; ++j)
                    reply << ' ' << (j == 0 ? p.joints[j].nominal - .45f : p.joints[j].nominal);
                leg.reply(at, reply.str());
            };
            refresh(t);
            float hip_pitch = 0;
            for (int k = 1; k <= 36; ++k) {
                ss.tick(ss.tick() + 1);
                ss.crc(crc(ss));
                const int64_t at = t + k*2*ms;
                leg.owner(at, 0, "");
                leg.state(at, ss);
                if (k % 5 == 0) refresh(at);
                auto cmd = leg.tick(at);
                require(cmd.has_value(), "leg envelope tick failed");
                hip_pitch = cmd->motor_cmd()[0].q();
            }
            require(hip_pitch <= p.joints[0].nominal - .30f,
                    "leg torque envelope still clamped");
        }
        {
            auto minor = d;
            Pad held{};
            held.ly(.5f);
            minor.remote(t, held);
            State slight = s;
            slight.motor_state()[0].q(p.joints[0].hi + POSITION_TOLERANCE * .5f);
            slight.tick(s.tick() + 1);
            slight.crc(crc(slight));
            minor.owner(t, 0, "");
            minor.state(t, slight);
            auto cmd = axes(minor.request(t + 20*ms));
            require(cmd[1] > .4f, "tiny limit noise latched zero speed");
        }
        {
            auto recover = d;
            Pad held{};
            held.ly(.5f);
            recover.remote(t, held);
            State over = s;
            over.motor_state()[0].q(p.joints[0].hi + POSITION_TOLERANCE + .01f);
            over.tick(s.tick() + 1);
            over.crc(crc(over));
            recover.owner(t, 0, "");
            recover.state(t, over);
            require(recover.phase()==Drive::POLICY, "single limit stopped policy");
            auto cmd = axes(recover.request(t + 20*ms));
            require(cmd[0] == 0 && cmd[1] == 0 && cmd[2] == 0,
                    "recovery kept velocity command");
        }
        {
            // Speed and estimated torque excursions during walking keep the
            // controller and motors powered and latch zero velocity.
            auto speed = d;
            Pad held{};
            held.ly(.5f);
            speed.remote(t, held);
            State fast = s;
            fast.motor_state()[2].dq(p.joints[2].speed + .14f);
            fast.tick(s.tick() + 1);
            fast.crc(crc(fast));
            speed.owner(t, 0, "");
            speed.state(t, fast);
            require(speed.phase()==Drive::POLICY, "single speed limit stopped policy");
            auto cmd = axes(speed.request(t + 20*ms));
            require(cmd[0] == 0 && cmd[1] == 0 && cmd[2] == 0,
                    "speed recovery kept velocity command");

            auto effort = d;
            effort.remote(t, held);
            State loaded = s;
            loaded.motor_state()[3].tau_est(p.joints[3].effort + 1.f);
            loaded.tick(s.tick() + 1);
            loaded.crc(crc(loaded));
            effort.owner(t, 0, "");
            effort.state(t, loaded);
            require(effort.phase()==Drive::POLICY, "single effort limit stopped policy");
            cmd = axes(effort.request(t + 20*ms));
            require(cmd[0] == 0 && cmd[1] == 0 && cmd[2] == 0,
                    "effort recovery kept velocity command");
        }
        {
            // A zero-speed request keeps StepJEPA in control: its accepted
            // balance action is applied, rather than freezing joints natively.
            auto follow = d;
            Pad stop{};
            stop.keys(A);
            follow.remote(t + 1*ms, stop);
            auto request = follow.request(t + 2*ms);
            require(axes(request)[0] == 0 && axes(request)[1] == 0 && axes(request)[2] == 0,
                    "A recovery did not request zero speed");
            std::istringstream in(request);
            std::string tag;
            uint64_t id;
            int phase;
            in >> tag >> id >> phase;
            std::ostringstream response;
            response << "OK " << id;
            for (size_t i = 0; i < 29; ++i)
                response << ' ' << p.joints[i].nominal + (i == 0 ? .12f : 0.f);
            follow.reply(t + 2*ms, response.str());
            follow.owner(t + 2*ms, 0, "");
            auto command = follow.tick(t + 2*ms);
            require(command.has_value(), "zero-speed recovery did not publish");
            require(command->motor_cmd()[0].q() > p.joints[0].nominal + 1e-6f,
                    "zero-speed recovery froze joints instead of following StepJEPA");
        }
        {
            // A is an operator zero-speed button; it neither ends the session
            // nor prevents a later L1+X recovery after a stable interval.
            auto manual = d;
            Pad held{};
            held.ly(.5f);
            manual.remote(t, held);
            Pad stop{};
            stop.keys(A);
            manual.remote(t + 1*ms, stop);
            auto cmd = axes(manual.request(t + 20*ms));
            require(manual.phase()==Drive::POLICY, "A stopped the policy session");
            require(cmd[0] == 0 && cmd[1] == 0 && cmd[2] == 0,
                    "A did not latch zero velocity");

            auto resume = d;
            resume.remote(t, held);
            resume.remote(t + 1*ms, stop);
            State safe = s;
            const int64_t ready_at = t + 600*ms;
            for (int64_t at = t + 10*ms; at <= ready_at; at += 10*ms) {
                safe.tick(safe.tick() + 1);
                safe.crc(crc(safe));
                resume.owner(at, 0, "");
                resume.state(at, safe);
            }
            auto request = resume.request(ready_at);
            require(axes(request)[0] == 0 && axes(request)[1] == 0,
                    "zero recovery request was not zero");
            std::istringstream in(request);
            std::string tag;
            uint64_t id;
            int phase;
            in >> tag >> id >> phase;
            std::ostringstream response;
            response << "OK " << id;
            for (size_t i = 0; i < 29; ++i)
                response << ' ' << p.joints[i].nominal;
            resume.reply(ready_at, response.str());
            Pad idle{};
            resume.remote(ready_at + 1*ms, idle);
            Pad l1{};
            l1.keys(L1);
            resume.remote(ready_at + 2*ms, l1);
            Pad resume_x{};
            resume_x.keys(L1|X);
            auto crossed = resume;
            crossed.request(ready_at + 2*ms);
            crossed.remote(ready_at + 3*ms, resume_x);
            crossed.reply(ready_at + 4*ms, "OK " + std::to_string(id+1) +
                          response.str().substr(response.str().find(' ', 3)));
            require(crossed.request(ready_at + 20*ms).find(" DROP " + std::to_string(id+1))
                    != std::string::npos, "pre-clear reply accepted");
            resume.remote(ready_at + 3*ms, resume_x);
            Pad forward{};
            forward.ly(.5f);
            resume.remote(ready_at + 4*ms, forward);
            auto next = axes(resume.request(ready_at + 20*ms));
            require(next[1] > .4f, "L1+X did not clear zero recovery");
        }
    }
    const auto latched = d.phase();
    buttons(0);
    require(d.phase()==latched, "release stopped latched control");
    reject([&]{buttons(L1|512);}, "stop or unsupported button");
    reject([&]{d.tick(t+20*ms);}, "stale mode, policy or state");
    {
        auto overrun = d;
        State fresher = s;
        fresher.tick(s.tick() + 1);
        fresher.crc(crc(fresher));
        overrun.owner(t + 9*ms, 0, "");
        overrun.state(t + 9*ms, fresher);
        reject([&]{overrun.tick(t + 27*ms);}, "sender overrun");
    }
    auto copy = d;
    {
        Pad idle{};
        copy.remote(t+100*ms,idle);
        require(copy.phase()==latched, "idle remote stopped latched control");
    }
    reject([&]{copy.owner(t+500*ms,0,"");}, "ownership interrupted");
    // G1 firmware can publish different valid samples with the same tick.
    // Ignore the duplicate without refreshing the 20 ms feedback freshness guard.
    copy.state(t, s);
    reject([&]{copy.tick(t+19*ms);}, "stale mode, policy or state");
    auto old = d;
    auto old_state = s;
    old_state.tick(s.tick() - 1);
    old_state.crc(crc(old_state));
    reject([&]{old.state(t, old_state);}, "duplicate_or_old_tick");
    s.motor_state()[0].motorstate(1);
    reject(state,"motor status or temperature");
    s.motor_state()[0].motorstate(0);
    if (p.allow_policy == 1) {
        // A StepJEPA position excursion is handed back to the policy as a
        // zero-speed recovery instead of terminating the powered session.
        auto limited = d;
        auto outside = s;
        outside.motor_state()[0].q(p.joints[0].lo - RECOVERY_MARGIN - .01f);
        outside.tick(s.tick() + 1);
        outside.crc(crc(outside));
        limited.owner(t, 0, "");
        limited.state(t, outside);
        require(limited.phase()==Drive::POLICY, "StepJEPA overshoot stopped policy");
        auto cmd = axes(limited.request(t + 20*ms));
        require(cmd[0] == 0 && cmd[1] == 0 && cmd[2] == 0,
                "StepJEPA overshoot did not latch zero speed");
    } else {
        auto limited = d;
        auto outside = s;
        outside.motor_state()[0].q(p.joints[0].lo - RECOVERY_MARGIN - .01f);
        outside.tick(s.tick() + 1);
        outside.crc(crc(outside));
        reject([&]{limited.state(t,outside);}, "measured joint limit");
    }
    auto drift = d;
    auto displaced = s;
    displaced.motor_state()[0].q(p.joints[0].nominal + p.joints[0].error + .01f);
    displaced.tick(s.tick()+1);
    displaced.crc(crc(displaced));
    drift.state(t,displaced);
    // Active policy modes use the torque budget for every joint, so a real
    // joint-position error generates bounded restoring torque instead of the
    // old measured-relative tracking fault.
    auto cmd = drift.tick(t);
    require(cmd.has_value(), "torque-limited policy rejected tracking offset");
    const auto& m = cmd->motor_cmd()[0];
    require(std::abs(m.kp()*(m.q() - displaced.motor_state()[0].q()) -
                     m.kd()*displaced.motor_state()[0].dq()) <= p.joints[0].effort + 1e-3f,
            "tracking offset exceeded torque budget");
    auto dropout=d;
    dropout.request(t);
    reject([&]{dropout.tick(t + POLICY_TIMEOUT + ms);}, "policy timeout");
    reject([&]{dropout.reply(t, "OK "+std::to_string(seq+1)+" 999");}, "target limit");
    // Exchange requests and targets with the real Python inference path.
    int count=0;
    while (std::getline(std::cin,line)) {
        std::istringstream in(line);
        if (count%10==0) {
            unsigned keys=L1;
            pad.ly(.64f);
            if (p.allow_policy==2) {
                in >> keys >> pad.ly();
                require(bool(in),"missing buttons");
            }
            buttons(keys);
            d.owner(t,0,"");
            std::cout << d.request(t) << std::endl;
            std::string packet;
            require(bool(std::getline(std::cin,packet)), "missing reply");
            d.reply(t,packet);
        }
        for (auto& x : s.imu_state().quaternion()) in >> x;
        for (auto& x : s.imu_state().gyroscope()) in >> x;
        for (size_t i=0; i<29; ++i) {
            auto& j=s.motor_state()[i];
            in >> j.q() >> j.dq() >> j.tau_est();
        }
        require(bool(in), "invalid plant state");
        state();
        auto cmd=d.tick(t).value();
        std::cout << std::setprecision(9);
        for (int i=0; i<29; ++i) std::cout << cmd.motor_cmd()[i].q() << ' ';
        std::cout << std::endl;
        t+=2*ms;
        ++count;
    }
    std::cerr << "drive checks passed, servo packets=" << count << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "drive test failure: " << e.what() << '\n';
    return 1;
}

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

int main() try {
    std::string line;
    require(bool(std::getline(std::cin, line)), "supply synthetic profile");
    Profile p = Profile::parse(line);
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
    reject([&]{d.reply(t+35*ms,"OK 1");}, "late policy");
    d.reply(t, "OK 1");
    buttons(L1);
    buttons(L1|A);
    require(!d.tick(t), "armed with buttons held at boot");
    buttons(0);
    buttons(L1);
    buttons(L1|A);
    require(d.phase()==Drive::ALIGN, "alignment missing");
    buttons(L1);
    int seq=1;
    for (int i=0; i<=1500; ++i) {
        if (!(i%10)) {
            d.owner(t, 0, "");
            buttons(L1);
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
        const float limit = p.allow_policy == 2 ? p.joints[0].error : p.settle;
        es.motor_state()[0].q(p.joints[0].nominal + limit + .01f);
        es.tick(s.tick() + 1);
        es.crc(crc(es));
        Pad xp{};
        xp.keys(L1|X);
        early.owner(t, 0, "");
        early.state(t, es);
        early.remote(t, xp);
        require(early.phase()==Drive::HOLD, "unsettled X switched state");
        if (p.allow_policy == 2) {
            auto envelope = d;
            State inside = s;
            inside.motor_state()[0].q(p.joints[0].nominal + p.settle + .01f);
            inside.tick(s.tick() + 1);
            inside.crc(crc(inside));
            envelope.owner(t, 0, "");
            envelope.state(t, inside);
            envelope.remote(t, xp);
            require(envelope.phase()==Drive::STAND, "stand envelope rejected");
        }
    }
    // A policy step may take 25 ms (<35 ms deadline). Freshness is measured
    // from response completion, so a 20 ms next cadence remains valid even
    // though the original request is 45 ms old.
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
        for (int dt = 0; dt <= 20; dt += 2) {
            if (dt) advance(t + dt*ms);
            slow.owner(t + dt*ms, 0, "");
            require(slow.tick(t + dt*ms).has_value(), "slow response rejected");
        }
        slow.reply(t + 25*ms, "OK " + std::to_string(seq + 1));
        slow.request(t + 25*ms);
        for (int dt = 27; dt <= 45; dt += 2) {
            advance(t + dt*ms);
            slow.owner(t + dt*ms, 0, "");
            require(slow.tick(t + dt*ms).has_value(), "slow response rejected");
        }
    }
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
    } else {
        require(d.phase()==Drive::HOLD, "unauthorized entry");
        auto confirm = [&](bool ready) {
            d.request(t);
            d.reply(t, (ready ? "READY " : "OK ") + std::to_string(++seq));
        };
        confirm(true);
        require(d.phase()==Drive::HOLD, "early X queued");
        buttons(L1);
        buttons(L1|X);
        confirm(false);
        require(d.phase()==Drive::HOLD, "stale authorization");
        confirm(true);
        require(d.phase()==Drive::HOLD, "automatic walk");
        buttons(L1);
        buttons(L1|X);
        confirm(true);
        require(d.phase()==Drive::POLICY, "no policy");
    }
    reject([&]{buttons(0);}, "enable released");
    reject([&]{buttons(L1|512);}, "stop or unsupported button");
    reject([&]{d.tick(t+20*ms);}, "stale mode, policy, state or remote");
    reject([&]{d.tick(t+9*ms);}, "sender overrun");
    auto copy = d;
    reject([&]{copy.remote(t+100*ms,pad);}, "remote interrupted");
    reject([&]{copy.owner(t+500*ms,0,"");}, "ownership interrupted");
    // G1 firmware can publish different valid samples with the same tick.
    // Ignore the duplicate without refreshing the 20 ms feedback freshness guard.
    copy.state(t, s);
    reject([&]{copy.tick(t+19*ms);}, "stale mode, policy, state or remote");
    auto old = d;
    auto old_state = s;
    old_state.tick(s.tick() - 1);
    old_state.crc(crc(old_state));
    reject([&]{old.state(t, old_state);}, "duplicate_or_old_tick");
    s.motor_state()[0].motorstate(1);
    reject(state,"motor status or temperature");
    s.motor_state()[0].motorstate(0);
    auto drift = d;
    auto displaced = s;
    displaced.motor_state()[0].q(p.joints[0].nominal + p.joints[0].error + .01f);
    displaced.tick(s.tick()+1);
    displaced.crc(crc(displaced));
    drift.state(t,displaced);
    reject([&]{drift.tick(t);}, "feedback error slot=0");
    auto dropout=d;
    dropout.request(t);
    reject([&]{dropout.tick(t+35*ms);}, "policy timeout");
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

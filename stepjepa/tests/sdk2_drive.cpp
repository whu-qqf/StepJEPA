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
        require(d.phase()==Drive::POLICY, "no policy");
    }
    reject([&]{buttons(0);}, "enable released");
    reject([&]{buttons(L1|512);}, "stop or unsupported button");
    reject([&]{d.tick(t+20*ms);}, "stale mode, policy, state or remote");
    reject([&]{d.tick(t+9*ms);}, "sender overrun");
    auto copy = d;
    reject([&]{copy.remote(t+100*ms,pad);}, "remote interrupted");
    reject([&]{copy.owner(t+500*ms,0,"");}, "ownership interrupted");
    reject([&]{copy.state(t,s);}, "duplicate_or_old_tick");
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

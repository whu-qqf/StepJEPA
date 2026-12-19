// In-memory G1-29 plant adapter. No DDS participant, topics or hardware access.
// stdin: profile, then 2 ms plant samples. stdout: requests and DriveSample records.
#include "drive.hpp"
#include <iostream>

using namespace sj;

int main() try {
    std::string line;
    require(bool(std::getline(std::cin, line)), "missing profile");
    const auto p = Profile::parse(line);
    require(p.allow_policy == 1, "expected single policy");
    Drive drive(p);
    int64_t t = 1000*ms;
    State s{};
    s.mode_machine(p.machine);
    s.imu_state().quaternion()[0] = 1;
    for (int i=0; i<29; ++i) s.motor_state()[i].q(p.joints[i].nominal);
    auto feedback = [&] {
        drive.owner(t, 0, "");
        s.tick(s.tick()+1);
        s.crc(crc(s));
        drive.state(t, s);
    };
    Pad pad{};
    auto keys = [&](unsigned k) { pad.keys(k); drive.remote(t, pad); };
    int seq = 0;
    auto ready = [&] {
        drive.request(t);
        drive.reply(t, "OK " + std::to_string(++seq));
    };
    // A virtual stand holds the nominal pose throughout the native gain ramp.
    feedback();
    ready();
    keys(0);
    keys(L1);
    keys(L1 | A);
    keys(0);
    for (int i=0; i<=1500; ++i) {
        if (i && i%10==0) ready();
        feedback();
        drive.tick(t).value();
        t += 2*ms;
    }
    require(drive.phase() == Drive::HOLD, "virtual alignment failed");
    feedback();
    keys(L1);
    keys(L1 | X);
    ready();
    require(drive.phase() == Drive::POLICY, "virtual handoff failed");
    const int64_t start = t;
    int64_t deliver = -1;
    std::string answer;
    int step = 0;
    std::cout << "SIM " << sizeof(DriveSample) << " " << seq << std::endl;
    while (std::getline(std::cin,line)) {
        std::istringstream in(line);
        int lag;
        in >> lag >> pad.ly() >> pad.rx();
        for (auto& x : s.imu_state().quaternion()) in >> x;
        for (auto& x : s.imu_state().gyroscope()) in >> x;
        for (int j=0; j<29; ++j) {
            auto& motor = s.motor_state()[j];
            in >> motor.q() >> motor.dq() >> motor.tau_est();
        }
        require(in && lag >= 0 && lag < 10, "invalid plant input");
        require(!(in >> line), "trailing plant fields");
        feedback();
        if (step%10 == 0) {
            keys(0);
            std::cout << drive.request(t) << std::endl;
            require(bool(std::getline(std::cin,answer)), "missing simulated policy");
            deliver = step + lag;
        }
        if (step == deliver) drive.reply(t, answer);
        DriveSample record{};
        auto cmd = drive.tick(t, &record).value();
        require(cmd.crc() == crc(cmd), "invalid simulated packet");
        record.sent_ns = t-start;
        record.feedback_ns -= start;
        std::cout.write(reinterpret_cast<const char*>(&record), sizeof(record)).flush();
        ++step;
        t += 2*ms;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "STOP " << e.what() << std::endl;
    return 1;
}

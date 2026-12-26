// Workstation test. Hard-coded loopback, test domain, private topics and disabled motors.
#include "state.hpp"
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <thread>
#include <unistd.h>

using Cmd = unitree_hg::msg::dds_::LowCmd_;
using namespace std::chrono_literals;

static void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

static void fixtures() {
    // Golden CRC values computed independently with the SDK2 Python native CRC library.
    sj::State state{};
    state.mode_machine(5);
    state.tick(1234);
    state.imu_state().quaternion()[0] = 1;
    state.motor_state()[28].q(-.25f);
    check(sj::crc(state) == 0x5637b542, "LowState CRC vector");
    Cmd cmd{};
    cmd.mode_machine(5);
    cmd.motor_cmd()[28].q(.75f);
    check(sj::crc(cmd) == 0x555be4df, "LowCmd CRC vector");
    sj::Filter filter;
    state.crc(sj::crc(state));
    check(!filter.reject(state), "valid state rejected");
    check(filter.reject(state), "duplicate accepted");
    state.tick(1235);
    check(filter.reject(state), "bad CRC accepted");
    state.mode_pr(1);
    state.crc(sj::crc(state));
    check(filter.reject(state), "AB accepted");
    state.mode_pr(0);
    state.mode_machine(6);
    state.crc(sj::crc(state));
    check(filter.reject(state), "changed machine accepted");
    state.mode_machine(5);
    state.motor_state()[17].dq(std::numeric_limits<float>::infinity());
    state.crc(sj::crc(state));
    check(filter.reject(state), "invalid joint accepted");
    state.motor_state()[17].dq(0);
    filter = {};
    for (auto t : {UINT32_MAX, 0u}) {
        state.tick(t);
        state.crc(sj::crc(state));
        check(!filter.reject(state), "tick wrap rejected");
    }
}

template<class T>
class Echo {
    std::mutex lock;
    std::condition_variable ready;
    T received{};
    bool delivered = false;
    unitree::robot::ChannelSubscriber<T> input;
    unitree::robot::ChannelPublisher<T> output;
public:
    explicit Echo(const std::string& topic) : input(topic), output(topic) {
        input.InitChannel([this](const void* data) {
            std::lock_guard<std::mutex> guard(lock);
            received = *static_cast<const T*>(data);
            delivered = true;
            ready.notify_one();
        }, 0);
        output.InitChannel();
    }
    T transfer(const T& msg) {
        check(output.Write(msg), "write failed");
        std::unique_lock<std::mutex> guard(lock);
        check(ready.wait_for(guard, 2s, [&] { return delivered; }), "DDS echo timeout");
        delivered = false;
        check(received == msg && sj::crc(received) == received.crc(), "payload or CRC mismatch");
        return received;
    }
};

int main() try {
    fixtures();
    unitree::robot::ChannelFactory::Instance()->Init(137, "lo");
    const auto prefix = "rt/stepjepa_test_" + std::to_string(getpid());
    Echo<sj::State> states(prefix + "/state");
    Echo<Cmd> commands(prefix + "/command");
    std::this_thread::sleep_for(200ms);
    sj::Filter filter;
    uint32_t frames = 0;
    std::array<float, 7 + 29 * 4> row;
    while (std::cin.read(reinterpret_cast<char*>(row.data()), sizeof(row))) {
        sj::State state{};
        Cmd command{};
        state.tick(++frames);
        state.imu_state().accelerometer() = {.1f, -.2f, 9.81f};
        state.mode_machine(5);  // synthetic fixture only
        command.mode_machine(state.mode_machine());
        std::copy_n(row.begin(), 4, state.imu_state().quaternion().begin());
        std::copy_n(row.begin() + 4, 3, state.imu_state().gyroscope().begin());
        for (size_t i = 0; i < 29; ++i) {
            state.motor_state()[i].q(row[7 + i]);
            state.motor_state()[i].dq(row[7 + 29 + i]);
            command.motor_cmd()[i].q(row[7 + 58 + i]);
            command.motor_cmd()[i].tau(row[7 + 87 + i]);
        }
        state.crc(sj::crc(state));
        command.crc(sj::crc(command));
        const auto received = states.transfer(state);
        if (auto why = filter.reject(received)) throw std::runtime_error(why);
        const auto stamp = sj::clock_ns();
        const auto echo = commands.transfer(command);
        for (const auto& j : echo.motor_cmd()) check(!j.mode(), "enabled slot");
        std::cout << sj::record(received, stamp) << std::endl;
    }
    check(frames && std::cin.eof() && !std::cin.gcount(), "empty or truncated input");
    std::cerr << "SDK2 loopback verified " << frames << " state and command pairs\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Loopback failure: " << e.what() << '\n';
    return 1;
}

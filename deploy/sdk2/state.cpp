// Read-only G1 receiver. No channel publisher, motion client, or controller handoff.
#include "state.hpp"
#if __has_include("trace.hpp")
#include "trace.hpp"
#endif
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <atomic>
#include <csignal>
#include <iostream>
#include <mutex>
#include <net/if.h>
#include <thread>

namespace {
volatile std::sig_atomic_t done = 0;
void interrupt(int) { done = 1; }
}

int main(int argc, char** argv) try {
    if (argc != 2 || !if_nametoindex(argv[1])) {
        std::cerr << "Usage: stepjepa_state EXISTING_NETWORK_INTERFACE\n";
        return 2;
    }
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
    std::signal(SIGPIPE, SIG_IGN);
    unitree::robot::ChannelFactory::Instance()->Init(0, argv[1]);
    std::atomic<int64_t> last{0};
    std::atomic<bool> failed{false};
    std::mutex mutex;
#if __has_include("trace.hpp")
    sj::Tap tap("receiver");
#endif
    sj::Filter filter;
    const auto started = sj::clock_ns();
    unitree::robot::ChannelSubscriber<sj::State> sub("rt/lowstate");
    sub.InitChannel([&](const void* data) {
        const auto now = sj::clock_ns();
        std::lock_guard<std::mutex> lock(mutex);
        if (failed || done) return;
        const auto& s = *static_cast<const sj::State*>(data);
        const char* why = nullptr;
        auto verdict = filter.check(s, &why);
#if __has_include("trace.hpp")
        tap.put(sj::LOW, now, s.tick(), unsigned(verdict), false, &s, sizeof(s));
#endif
        if (verdict == sj::Filter::Verdict::Duplicate) return;
        if (verdict == sj::Filter::Verdict::Error) {
            std::cerr << "LowState rejected: " << (why ? why : "invalid state") << '\n';
            failed = true;
            return;
        }
        if (last && now - last.load() >= 250000000) {
            std::cerr << "LowState interrupted\n";
            failed = true;
            return;
        }
        last = now;
        if (!(std::cout << sj::record(s, now) << std::endl)) failed = true;
    }, 0);
    while (!done && !failed) {
        auto stamp = last.load();
        if (sj::clock_ns() - (stamp ? stamp : started) >= (stamp ? 250000000LL : 10000000000LL)) {
            std::cerr << (stamp ? "LowState timeout" : "No LowState received in 10 s") << '\n';
            failed = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    sub.CloseChannel();
    return failed ? 3 : 0;
} catch (const std::exception& e) {
    std::cerr << "SDK2 receiver failed: " << e.what() << '\n';
    return 4;
}

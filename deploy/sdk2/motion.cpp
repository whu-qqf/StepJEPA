// Opt-in supported-rig experiment. Never linked into the shadow executable.
#include "trace_drive.hpp"
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <atomic>
#include <csignal>
#include <iostream>
#include <mutex>
#include <thread>
#include <net/if.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

using namespace std::chrono_literals;
namespace {
volatile std::sig_atomic_t stop = 0;
void interrupt(int) { stop = 1; }

std::optional<std::string> receive(int fd, int flags) {
    char data[16384];
    auto n = recv(fd, data, sizeof(data), flags | MSG_TRUNC);
    if (n < 0 && (flags & MSG_DONTWAIT) && (errno == EAGAIN || errno == EWOULDBLOCK))
        return std::nullopt;
    sj::require(n > 0 && size_t(n) <= sizeof(data), "policy disconnected or malformed packet");
    return std::string(data, n);
}

// One motion helper per Linux network namespace. Cannot exclude external publishers.
int lock_host() {
    int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strcpy(addr.sun_path + 1, "stepjepa.g1.rig");
    sj::require(fd >= 0 && !bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
                "another rig session or failed host lock");
    return fd;
}
}

int main(int argc, char** argv) try {
    if ((argc != 4 && argc != 5) || std::string(argv[1]) != "--supported-rig" ||
        !if_nametoindex(argv[2]) || std::string(argv[2]) == "lo") {
        std::cerr << "Requires the supported-rig supervisor, interface and private socket\n";
        return 2;
    }
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
    const int fd = std::stoi(argv[3]);
    int type = 0;
    socklen_t len = sizeof(type);
    sj::require(fd >= 3 && !getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &len) &&
                type == SOCK_SEQPACKET, "bad policy socket");
    const auto profile = sj::Profile::parse(receive(fd, 0).value());
    sj::DriveSample* trace = nullptr;
    size_t trace_index = 0;
    constexpr size_t capacity = 15000;
    if (argc == 5) {
        const int trace_fd = std::stoi(argv[4]);
        const size_t bytes = capacity * sizeof(sj::DriveSample);
        struct stat info{};
        sj::require(trace_fd >= 3 && !fstat(trace_fd, &info) && S_ISREG(info.st_mode) &&
                    info.st_size == off_t(bytes), "bad telemetry buffer");
        void* memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, trace_fd, 0);
        sj::require(memory != MAP_FAILED, "cannot map telemetry buffer");
        trace = static_cast<sj::DriveSample*>(memory);
    }
    const int session = lock_host();
    using namespace unitree::robot;
    ChannelFactory::Instance()->Init(0, argv[2]);
    b2::MotionSwitcherClient switcher;
    switcher.SetTimeout(.25f);
    switcher.Init();
    sj::Drive drive(profile);
    sj::Audit audit(drive);
    std::mutex mutex;
    std::atomic<bool> failed{false};
    auto with_drive = [&](auto fn) {
        std::lock_guard<std::mutex> lock(mutex);
        if (stop || failed) return;
        try {
            fn(sj::clock_ns());
        } catch (const std::exception& e) {
            if (audit.tap) audit.emit(sj::FAULT,sj::clock_ns(),e.what(),std::strlen(e.what()));
            if (std::string(e.what()) == "end of supported trial" ||
                std::string(e.what()) == "stop or unsupported button") {
                stop = 1;
            } else {
                failed = true;
            }
            std::cerr << "Motion stopped: " << e.what() << '\n';
        }
    };
    auto check_mode = [&] {
        std::string form, name;
        int status = switcher.CheckMode(form, name);
        with_drive([&](auto now) { audit.owner(now, status, name); });
    };
    check_mode();
    if (failed || stop) return 3;

    ChannelSubscriber<sj::State> states("rt/lowstate");
    ChannelSubscriber<sj::Pad> buttons("rt/wirelesscontroller");
    ChannelPublisher<sj::Command> commands("rt/lowcmd");
    states.InitChannel([&](const void* ptr) {
        with_drive([&](auto now) { audit.state(now, *static_cast<const sj::State*>(ptr)); });
    }, 0);
    buttons.InitChannel([&](const void* ptr) {
        with_drive([&](auto now) { audit.pad(now, *static_cast<const sj::Pad*>(ptr)); });
    }, 0);
    commands.InitChannel();
    auto started = sj::clock_ns();
    auto next = std::chrono::steady_clock::now();
    int64_t next_request = 0;
    std::thread monitor([&] {
        try {
            while (!stop && !failed) {
                std::this_thread::sleep_for(100ms);
                if (!stop && !failed) check_mode();
            }
        } catch (...) {
            failed = true;
            std::cerr << "Mode check failed\n";
        }
    });
    while (!stop && !failed) {
        with_drive([&](auto now) {
            audit.emit(sj::CYCLE,now);
            sj::require(drive.phase() != sj::Drive::WAIT || now-started < 60'000*sj::ms,
                        "rig arming timeout");
            if (auto response = receive(fd, MSG_DONTWAIT)) {
                if (audit.tap) audit.emit(sj::RECEIVE,sj::clock_ns());
                audit.reply(now,*response);
            }
            if (!drive.ready()) {
                sj::require(now-started < 5'000*sj::ms, "missing state or mode check");
                return;
            }
            if (!drive.waiting() && now >= next_request) {
                auto req = audit.request(now);
                sj::require(send(fd, req.data(), req.size(), MSG_DONTWAIT | MSG_NOSIGNAL) ==
                            ssize_t(req.size()), "policy request failed");
                if (audit.tap) audit.emit(sj::DISPATCH,sj::clock_ns());
                next_request = next_request ? next_request + 20*sj::ms : now + 20*sj::ms;
                if (next_request <= now) next_request = now + 20*sj::ms;
            }
            auto* sample = trace && drive.phase() != sj::Drive::WAIT ? &trace[trace_index] : nullptr;
            if (sample) sample->sent_ns = 0;
            sj::DriveSample extra;
            if (!sample && audit.tap && drive.phase()!=sj::Drive::WAIT) {
                extra.sent_ns=0;
                sample=&extra;
            }
            if (auto cmd = drive.tick(now, sample)) {
                // A short scheduling delay is preferable to dropping control.
                // Freshness of feedback, mode and policy remains enforced.
                sj::require(!stop && sj::clock_ns() - now < 8*sj::ms, "late publication");
                const bool written=commands.Write(*cmd);
                if (!written && audit.tap) audit.emit(sj::WRITE_FAILED,now,sample,sizeof(*sample));
                sj::require(written, "SDK2 write failed");
                if (sample) {
                    sample->sent_ns = sj::clock_ns();
                    if (audit.tap) audit.emit(sj::WRITE_OK,now,sample,sizeof(*sample));
                    if (trace) trace_index = (trace_index + 1) % capacity;
                }
            } else audit.emit(sj::IDLE,now);
        });
        next += 2ms;
        if (next < std::chrono::steady_clock::now()) next = std::chrono::steady_clock::now() + 2ms;
        std::this_thread::sleep_until(next);
    }
    monitor.join();
    if (audit.tap) {
        std::lock_guard<std::mutex> lock(mutex);
        audit.text(sj::EXIT,sj::clock_ns(),failed ? "failure" : "stop");
    }
    if (failed) {
        // A fatal state callback can still be unwinding inside the SDK2
        // subscriber thread. Let process exit close the DDS resources instead
        // of racing CloseChannel against that callback.
        close(session);
        std::cerr.flush();
        _exit(3);
    }
    buttons.CloseChannel();
    states.CloseChannel();
    commands.CloseChannel();
    close(session);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Motion unavailable: " << e.what() << '\n';
    return 4;
}

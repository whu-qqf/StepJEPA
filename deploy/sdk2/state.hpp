#pragma once

#include <unitree/idl/hg/LowState_.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <time.h>

namespace sj {
using State = unitree_hg::msg::dds_::LowState_;
static_assert(sizeof(State) == 2092 && sizeof(State{}.motor_state()[0]) == 56);
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);

inline int64_t clock_ns() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

// Unitree HG checksum over aligned native words, excluding the final CRC field.
// Zero ABI padding explicitly. DDS carries fields, not C++ padding.
template <class T>
uint32_t crc(const T& msg) {
    std::array<uint8_t, sizeof(T)> bytes{};
    std::memcpy(bytes.data(), &msg, bytes.size());
    if constexpr (std::is_same_v<T, State>) {
        bytes[10] = bytes[11] = bytes[70] = bytes[71] = 0;
        for (size_t i = 72; i < 72 + 35 * 56; i += 56)
            std::memset(bytes.data() + i + 1, 0, 3);
    } else {
        static_assert(sizeof(T) == 1004);
        bytes[2] = bytes[3] = 0;
        for (size_t i = 4; i < 4 + 35 * 28; i += 28)
            std::memset(bytes.data() + i + 1, 0, 3);
    }
    uint32_t value = 0xffffffffu;
    for (size_t i = 0; i < sizeof(T) - 4; i += 4) {
        uint32_t word;
        std::memcpy(&word, bytes.data() + i, 4);
        value ^= word;
        for (int b = 0; b < 32; ++b)
            value = (value << 1) ^ ((value >> 31) ? 0x04c11db7u : 0u);
    }
    return value;
}

struct Filter {
    enum class Verdict { Ok, Duplicate, Error };

    bool seen = false;
    uint8_t machine = 0;
    uint32_t tick = 0;

    // The live G1 firmware can publish multiple valid samples with the same
    // tick. check() reports those as Duplicate so live consumers can ignore
    // them without refreshing freshness timers. reject() remains strict for
    // callers and tests that require a unique tick sequence.
    Verdict check(const State& s, const char** why = nullptr) {
        auto fail = [&](const char* reason) {
            if (why) *why = reason;
            return Verdict::Error;
        };
        if (s.crc() != crc(s)) return fail("bad_crc");
        if (s.mode_pr() != 0) return fail("not_PR");
        if (seen && s.mode_machine() != machine) return fail("machine_changed");
        double norm2 = 0;
        for (float x : s.imu_state().quaternion()) norm2 += double(x) * x;
        if (!(std::abs(std::sqrt(norm2) - 1.) < .02)) return fail("invalid_quaternion");
        for (float x : s.imu_state().gyroscope())
            if (!std::isfinite(x)) return fail("invalid_gyro");
        for (size_t i = 0; i < 29; ++i) {
            const auto& j = s.motor_state()[i];
            if (!std::isfinite(j.q()) || !std::isfinite(j.dq()) || !std::isfinite(j.tau_est()))
                return fail("invalid_joint");
        }
        if (seen) {
            uint32_t delta = s.tick() - tick;
            if (!delta) {
                if (why) *why = "duplicate_or_old_tick";
                return Verdict::Duplicate;
            }
            if (delta >= 0x80000000u) return fail("duplicate_or_old_tick");
        }
        seen = true;
        machine = s.mode_machine();
        tick = s.tick();
        return Verdict::Ok;
    }

    const char* reject(const State& s) {
        const char* why = nullptr;
        Verdict verdict = check(s, &why);
        if (verdict == Verdict::Ok) return nullptr;
        return why ? why : "duplicate_or_old_tick";
    }
};

inline std::string record(const State& s, int64_t ns) {
    std::ostringstream line;
    line << "SJ2 " << ns << ' ' << s.tick() << ' ' << unsigned(s.mode_machine())
         << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (float x : s.imu_state().quaternion()) line << ' ' << x;
    for (float x : s.imu_state().gyroscope()) line << ' ' << x;
    for (size_t i = 0; i < 29; ++i) {
        const auto& j = s.motor_state()[i];
        line << ' ' << j.q() << ' ' << j.dq() << ' ' << j.tau_est();
    }
    for (float x : s.imu_state().accelerometer()) line << ' ' << x;
    return line.str();
}
}  // namespace sj

#pragma once
#include "state.hpp"
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/go2/WirelessController_.hpp>
#include <algorithm>
#include <iostream>
#include <optional>

namespace sj {
using Command = unitree_hg::msg::dds_::LowCmd_;
using Pad = unitree_go::msg::dds_::WirelessController_;
using Joints = std::array<float, 29>;
constexpr int64_t ms = 1000000;
constexpr unsigned L1 = 2, A = 256, X = 1024;

inline void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

struct Limit {
    float lo, hi, kp, kd, rate, error, speed, effort, nominal;
};
struct Profile {
    // 0 posture only, 1 original StepJEPA, 2 opt-in dual policy
    int machine, allow_policy;
    float tilt, gyro, temp, settle, duration;
    std::array<Limit, 29> joints;

    static Profile parse(const std::string& packet) {
        Profile p{};
        std::istringstream in(packet);
        std::string magic;
        in >> magic >> p.machine >> p.allow_policy >> p.tilt >> p.gyro >> p.temp >> p.settle >> p.duration;
        require(in && magic == "G1PR2" && p.machine > 0 && p.machine <= 255 &&
                (p.allow_policy >= 0 && p.allow_policy <= 2) && p.tilt > 0 && p.tilt <= 1 && p.gyro > 0 && p.gyro <= 20 &&
                p.temp > 0 && p.temp <= 85 && p.settle > 0 && p.settle <= .2 &&
                p.duration >= 5 && p.duration <= 60, "bad rig profile");
        for (auto& j : p.joints) {
            in >> j.lo >> j.hi >> j.kp >> j.kd >> j.rate >> j.error >> j.speed >> j.effort >> j.nominal;
            require(in && -6 < j.lo && j.lo < j.nominal && j.nominal < j.hi && j.hi < 6 &&
                    j.kp > 0 && j.kp <= 500 && j.kd > 0 && j.kd <= 50 &&
                    j.rate > 0 && j.rate <= 30 && j.error >= p.settle && j.error <= 1 &&
                    j.speed > 0 && j.speed <= 50 && j.effort > 0 && j.effort <= 150,
                    "bad joint profile");
        }
        require(!(in >> magic), "trailing rig profile fields");
        return p;
    }
};

// All event timestamps are CLOCK_MONOTONIC in nanoseconds. A thrown exception
// terminates the session. No automatic rearming, recovery, or mode switching.
class Drive {
public:
    enum Phase { WAIT, ALIGN, HOLD, POLICY, STAND };
    explicit Drive(Profile profile) : p(profile) {}
    Phase phase() const { return stage; }
    void owner(int64_t now, int status, const std::string& mode) {
        require(status == 0 && mode.empty(), "motion service active or CheckMode failed");
        require(!checked || now - checked < 500*ms, "ownership interrupted");
        checked = now;
    }
    void state(int64_t now, const State& s) {
        const char* why = nullptr;
        auto verdict = filter.check(s, &why);
        if (verdict == Filter::Verdict::Duplicate) return;
        if (verdict == Filter::Verdict::Error) throw std::runtime_error(why ? why : "invalid state");
        require(!feedback || now - feedback < 20*ms, "feedback interrupted");
        require(s.mode_machine() == p.machine, "machine mismatch");
        const auto& q = s.imu_state().quaternion();
        require(1 - 2*(q[1]*q[1] + q[2]*q[2]) >= std::cos(p.tilt), "tilt");
        const auto& w = s.imu_state().gyroscope();
        require(std::hypot(w[0], w[1], w[2]) <= p.gyro, "gyro");
        for (size_t i = 0; i < 29; ++i) {
            const auto& j = s.motor_state()[i];
            const auto& l = p.joints[i];
            require(!j.motorstate() && std::max(j.temperature()[0], j.temperature()[1]) < p.temp,
                    "motor status or temperature");
            require(j.q() >= l.lo && j.q() <= l.hi && std::abs(j.dq()) <= l.speed &&
                    std::abs(j.tau_est()) <= l.effort, "measured joint limit");
            measured[i] = j.q();
            velocity[i] = j.dq();
        }
        feedback = now;
    }
    void remote(int64_t now, const Pad& r) {
        // The G1 wireless controller is event-driven: it streams while a key is
        // held and sends one neutral event on release. Gaps are normal in WAIT,
        // where no motor command is published; after arming the held L1 key must
        // keep the stream continuous.
        if (stage != WAIT) require(!radio || now - radio < 100*ms, "remote interrupted");
        for (float v : {r.lx(), r.ly(), r.rx(), r.ry()})
            require(std::abs(v) <= 1, "remote axis");
        unsigned keys = r.keys();
        require(!(keys & ~(L1 | A | X)), "stop or unsupported button");
        bool neutral = std::max({std::abs(r.lx()), std::abs(r.ly()), std::abs(r.rx()),
                                 std::abs(r.ry())}) <= .1f;
        if (stage == WAIT) {
            // Require release AFTER the policy handshake, then L1 alone, then A.
            if (!keys && neutral && replied) released = true;
            if (!neutral || (keys && keys != L1 && keys != (L1|A))) released = false;
            if (released && keys == (L1|A) && pad.keys() == L1) {
                fresh(now);
                initial = sent = measured;
                for (size_t i = 0; i < 29; ++i)
                    // Alignment starts from the measured pose, so a relaxed or
                    // hanging initial posture is valid. Only forbid energizing
                    // while a joint is still moving quickly.
                    require(std::abs(velocity[i]) < .3, "not at rest");
                armed = now;
                stage = ALIGN;
            }
        } else {
            require(keys & L1, "enable released");
            if (stage == ALIGN || stage == HOLD) require(neutral, "sticks moved before policy");
            if (!neutral || (keys != L1 && keys != (L1|X))) walk_requested = false;
            if (p.allow_policy && stage == HOLD && keys == (L1|X) && pad.keys() == L1) {
                fresh(now);
                // An early X is ignored rather than terminating the session.
                // The operator can keep holding L1 and press X after the
                // terminal announces that the posture has settled.
                if (policy_ready()) {
                    if (p.allow_policy == 2) {
                        stage = STAND;
                        switched = now;
                        for (size_t i = 0; i < 29; ++i) goal[i] = p.joints[i].nominal;
                    } else {
                        walk_requested = walk_ready;
                    }
                }
            } else if (p.allow_policy == 2 && pad.keys() == L1) {
                // Only fresh edges after neutral. Allow a return to stand at any time.
                if (stage == STAND && neutral && keys == (L1|X) && now-switched >= 1500*ms) {
                    fresh(now);
                    walk_requested = walk_ready;
                } else if (stage == POLICY && keys == (L1|A)) {
                    fresh(now);
                    stage = STAND;
                    walk_ready = false;
                    switched = now;
                }
            }
        }
        radio = now;
        pad = r;
    }
    // State and mode check are sufficient to enter the WAIT/request loop. The
    // remote stream is checked explicitly by fresh() once the rig is armed.
    bool ready() const { return feedback && checked; }
    std::string request(int64_t now) {
        require(!pending, "missing policy response");
        pending = now;
        asked = stage;
        std::ostringstream out;
        out << "REQ " << ++seq << ' ' << stage << ' ' << std::setprecision(9)
            << pad.lx() << ' ' << pad.ly() << ' ' << pad.rx();
        return out.str();
    }
    void reply(int64_t now, const std::string& packet) {
        require(pending && now >= pending && now - pending < 35*ms, "late policy");
        std::istringstream in(packet);
        std::string token;
        uint64_t id = 0;
        in >> token >> id;
        const bool gate = (asked == HOLD && p.allow_policy != 2) ||
                          (asked == STAND && p.allow_policy == 2);
        const bool ready = token == "READY";
        require(in && (token == "OK" || (gate && ready)) && id == seq, "policy sequence");
        if (asked == POLICY || asked == STAND) {
            for (size_t i = 0; i < 29; ++i) {
                in >> goal[i];
                require(in && goal[i] >= p.joints[i].lo && goal[i] <= p.joints[i].hi, "target limit");
            }
        }
        require(!(in >> token), "extra policy data");
        // Require a fresh positive confirmation as well as a manual X edge.
        // A rejected request never carries over into a later ready window.
        walk_ready = gate && asked == stage && ready;
        if (walk_requested && walk_ready && (stage != HOLD || policy_ready())) {
            if (stage == HOLD)
                for (size_t i = 0; i < 29; ++i) goal[i] = p.joints[i].nominal;
            stage = POLICY;
            walk_ready = false;
        }
        walk_requested = false;
        // Record completion time, not request time. The request itself still
        // has a 35 ms hard deadline; freshness is measured from the response so
        // a 20-35 ms policy step is allowed to slow the next 20 ms cadence.
        replied = now;
        pending = 0;
    }
    bool waiting() const { return pending != 0; }
    std::optional<Command> tick(int64_t now) {
        require(!pending || now - pending < 35*ms, "policy timeout");
        if (stage == WAIT) return std::nullopt;
        fresh(now);
        if (stage == HOLD && p.allow_policy && !ready_announced && policy_ready() &&
            (p.allow_policy == 2 || walk_ready)) {
            ready_announced = true;
            std::cerr << (p.allow_policy == 2 ? "Posture ready; press X for stand\n"
                                               : "Posture ready; press X for walking\n");
        }
        require(now - armed < p.duration*1e9, "end of supported trial");
        auto elapsed = last ? now-last : 2*ms;
        require(elapsed > 0 && elapsed < 10*ms, "sender overrun");
        last = now;
        double u = std::clamp((now-armed) / 3e9, 0., 1.);
        float blend = float(u*u*(3-2*u));
        Command cmd{};
        cmd.mode_pr(0);
        cmd.mode_machine(filter.machine);
        for (size_t i = 0; i < 29; ++i) {
            const auto& l = p.joints[i];
            float target = (stage == POLICY || stage == STAND) ? goal[i] : initial[i] + blend*(l.nominal-initial[i]);
            // Shape the demand before slew limiting. A measured tracking fault on
            // the previous command still trips, even if the next goal recovers.
            if (std::abs(sent[i] - measured[i]) > l.error)
                throw std::runtime_error("feedback error slot=" + std::to_string(i));
            float margin = .9f*l.error;
            target = std::clamp(target, measured[i]-margin, measured[i]+margin);
            float step = l.rate * std::min(elapsed, 2*ms) * 1e-9;
            sent[i] = std::clamp(sent[i] + std::clamp(target-sent[i], -step, step), l.lo, l.hi);
            float e = sent[i] - measured[i];
            if (std::abs(e) > l.error)
                throw std::runtime_error("tracking error slot=" + std::to_string(i) +
                                         " rad=" + std::to_string(e));
            auto& m = cmd.motor_cmd()[i];
            m.mode(1);
            m.q(sent[i]);
            m.kp(blend*l.kp);
            m.kd(blend*l.kd);
            m.dq(0);
            m.tau(0);
            require(std::abs(m.kp()*e - m.kd()*velocity[i]) <= l.effort, "estimated PD effort");
        }
        if (stage == ALIGN && u == 1) stage = HOLD;
        cmd.crc(crc(cmd));
        return cmd;
    }
private:
    bool policy_ready() const {
        for (size_t i = 0; i < 29; ++i) {
            // With the opt-in stand policy, the actor itself performs the final
            // convergence to its default pose. Keep the same per-joint error
            // envelope used while it is active. Without that actor, require the
            // stricter HOLD settle value before switching directly to walking.
            const float limit = p.allow_policy == 2 ? p.joints[i].error : p.settle;
            if (std::abs(measured[i] - p.joints[i].nominal) > limit ||
                std::abs(velocity[i]) >= .3) return false;
        }
        return true;
    }
    void fresh(int64_t t) const {
        require(ready() && replied && radio && t >= replied && t-replied < 40*ms &&
                t >= checked && t-checked < 500*ms && t >= feedback && t-feedback < 20*ms &&
                t >= radio && t-radio < 100*ms, "stale mode, policy, state or remote");
    }
    Profile p;
    Phase stage = WAIT, asked = WAIT;
    Filter filter{};
    Pad pad{};
    bool released = false;
    bool ready_announced = false;
    bool walk_ready = false, walk_requested = false;
    int64_t switched=0, feedback=0, radio=0, checked=0, armed=0, replied=0, pending=0, last=0;
    uint64_t seq=0;
    Joints initial{}, measured{}, velocity{}, sent{}, goal{};
};
} // namespace sj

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
struct DriveSample {
    int64_t sent_ns, feedback_ns;
    uint64_t reply_seq;
    uint32_t phase, zero_latched;
    Joints requested, before_rate, before_effort, target, kp, kd, dq_target, tau_ff;
    Joints position, velocity, tau_est;
    uint32_t feedback_tick;
};
static_assert(sizeof(DriveSample) == 36 + 11 * 29 * sizeof(float));
constexpr int64_t ms = 1000000;
constexpr unsigned L1 = 2, A = 256, X = 1024;
constexpr float POSITION_TOLERANCE = .01f;
constexpr float RECOVERY_MARGIN = .05f;
constexpr float MEASURED_SANITY = 6.0f;
constexpr float RECOVERY_SPEED = .30f;
constexpr int64_t RECOVERY_SETTLE = 500*ms;
constexpr int64_t POLICY_TIMEOUT = 55*ms;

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
        require(in && magic == (p.allow_policy == 1 ? "G1PR3" : "G1PR2") && p.machine > 0 && p.machine <= 255 &&
                (p.allow_policy >= 0 && p.allow_policy <= 2) && p.tilt > 0 && p.tilt <= 1 && p.gyro > 0 && p.gyro <= 20 &&
                p.temp > 0 && p.temp <= 85 && p.settle > 0 && p.settle <= .2 &&
                (p.duration == 0 || (p.duration >= 5 && p.duration <= 60)),
                "bad rig profile");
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

// All event timestamps are CLOCK_MONOTONIC in nanoseconds. Safety exceptions
// terminate the session. Motion excursions while a policy is active latch a
// powered zero-velocity recovery instead of dropping control.
class Drive {
public:
    enum Phase { WAIT, ALIGN, HOLD, POLICY, STAND };
    enum class Recovery { None, Operator, Protective, Blocked };
    Recovery recovery_state() const { return recovery; }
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
        const float gyro_norm = std::hypot(w[0], w[1], w[2]);
        if (gyro_norm > p.gyro) {
            std::cerr << "Gyro fault: norm=" << gyro_norm << " limit=" << p.gyro
                      << " phase=" << int(stage)
                      << " stand_ms=" << (stage == STAND ? (now - switched) / ms : int64_t(0)) << '\n';
            throw std::runtime_error("gyro");
        }
        // Keep the entry stage fixed for this state sample. A limit in one
        // joint must not make the remaining joints take a different path.
        const Phase entry = stage;
        const bool stepjepa_policy = p.allow_policy == 1 && entry == POLICY;
        const bool dual_policy = p.allow_policy == 2 && (entry == POLICY || entry == STAND);
        const bool policy_active = stepjepa_policy || dual_policy;
        const bool dual_walk = p.allow_policy == 2 && entry == POLICY;
        bool return_to_stand = false;
        bool safe_now = true;
        const char* excursion = nullptr;
        auto zero_for = [&](const char* why) {
            if (!excursion) excursion = why;
        };
        for (size_t i = 0; i < 29; ++i) {
            const auto& j = s.motor_state()[i];
            const auto& l = p.joints[i];
            require(!j.motorstate() && std::max(j.temperature()[0], j.temperature()[1]) < p.temp,
                    "motor status or temperature");
            if (j.q() < l.lo - POSITION_TOLERANCE || j.q() > l.hi + POSITION_TOLERANCE) {
                safe_now = false;
                const bool sanity = j.q() >= -MEASURED_SANITY && j.q() <= MEASURED_SANITY;
                const bool recoverable = sanity &&
                    (stepjepa_policy ||
                     (dual_policy && j.q() >= l.lo - RECOVERY_MARGIN &&
                                   j.q() <= l.hi + RECOVERY_MARGIN));
                if (!recoverable) {
                    std::cerr << "Measured joint limit slot=" << i << " q=" << j.q()
                              << " range=[" << l.lo << ',' << l.hi << "]\n";
                    throw std::runtime_error("measured joint limit");
                }
                if (!(recovery_mask & (1u << i))) {
                    recovery_mask |= (1u << i);
                    std::cerr << "Recoverable joint limit slot=" << i << " q=" << j.q()
                              << " range=[" << l.lo << ',' << l.hi << "]\n";
                }
                if (dual_walk) return_to_stand = true;
                else if (stepjepa_policy) zero_for("joint position");
            }
            if (std::abs(j.dq()) > l.speed) {
                safe_now = false;
                if (!(speed_mask & (1u << i))) {
                    speed_mask |= (1u << i);
                    std::cerr << "Measured joint speed slot=" << i << " dq=" << j.dq()
                              << " max_dq=" << l.speed << "\n";
                }
                if (!policy_active) throw std::runtime_error("measured joint limit");
                if (dual_walk) return_to_stand = true;
                else if (stepjepa_policy) zero_for("joint speed");
            }
            if (std::abs(j.dq()) >= RECOVERY_SPEED) safe_now = false;
            if (std::abs(j.tau_est()) > l.effort) {
                safe_now = false;
                if (!(effort_mask & (1u << i))) {
                    effort_mask |= (1u << i);
                    std::cerr << "Measured joint effort slot=" << i << " tau_est=" << j.tau_est()
                              << " max_tau=" << l.effort << "\n";
                }
                if (!policy_active) throw std::runtime_error("measured joint limit");
                if (dual_walk) return_to_stand = true;
                else if (stepjepa_policy) zero_for("joint effort");
            }
            measured[i] = j.q();
            velocity[i] = j.dq();
            measured_effort[i] = j.tau_est();
        }
        if (return_to_stand) {
            stage = STAND;
            walk_ready = false;
            walk_requested = false;
            switched = now;
            goal = measured;
            std::cerr << "Recoverable joint limit; returning to stand\n";
        }
        if (excursion) {
            if (recovery == Recovery::None || recovery == Recovery::Operator) {
                transition(Recovery::Protective, now);
                std::cerr << "Motion limit (" << excursion
                          << "); protective zero, motors remain powered\n";
            } else if (recovery == Recovery::Protective && now-zero_since >= RECOVERY_SETTLE) {
                block_resume("joint limit persisted or recurred");
            }
        }
        if (safe_now) {
            if (!limit_safe) safe_since = now;
            limit_safe = true;
        } else {
            limit_safe = false;
            safe_since = 0;
        }
        feedback = now;
    }
    void remote(int64_t now, const Pad& r) {
        // The G1 wireless controller is event-driven: it streams while an input
        // is active, sends one neutral event on release, and is silent when
        // idle. L1 is only a momentary modifier for A/X transitions; releasing
        // it after arming must not stop the latched control session.
        for (float v : {r.lx(), r.ly(), r.rx(), r.ry()})
            require(std::abs(v) <= 1, "remote axis");
        unsigned keys = r.keys();
        require(!(keys & ~(L1 | A | X)), "stop or unsupported button");
        bool neutral = std::max({std::abs(r.lx()), std::abs(r.ly()), std::abs(r.rx()),
                                 std::abs(r.ry())}) <= .1f;
        const bool a_pressed = (keys & A) && !(pad.keys() & A);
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
                        // StepJEPA is itself the standing controller in
                        // single-policy mode: enter it with zero velocity.
                        walk_requested = true;
                    }
                }
            } else if (p.allow_policy == 2) {
                // Only fresh edges after neutral. Allow a return to stand at any time.
                if (stage == STAND && neutral && keys == (L1|X) && pad.keys() == L1 &&
                    now-switched >= 1500*ms) {
                    fresh(now);
                    walk_requested = walk_ready;
                } else if (stage == POLICY && a_pressed &&
                           (keys == A || (keys == (L1|A) && pad.keys() == L1))) {
                    fresh(now);
                    stage = STAND;
                    walk_ready = false;
                    walk_requested = false;
                    switched = now;
                }
            } else if (p.allow_policy == 1 && stage == POLICY) {
                // A (alone or with the L1 modifier) requests a powered zero-speed
                // recovery. It never ends the session or removes motor support.
                if (a_pressed && (keys == A || keys == (L1|A))) {
                    fresh(now);
                    if (recovery == Recovery::None) {
                        transition(Recovery::Operator, now);
                        std::cerr << "Operator zero velocity requested\n";
                    }
                } else if ((recovery == Recovery::Operator || recovery == Recovery::Protective) &&
                           neutral && keys == (L1|X) && pad.keys() == L1 &&
                           limit_safe && safe_since && now-safe_since >= RECOVERY_SETTLE &&
                           now-zero_since >= RECOVERY_SETTLE && zero_reply &&
                           now >= zero_reply && now-zero_reply < 40*ms && !at_limit_since) {
                    fresh(now);
                    transition(Recovery::None, now);
                    recovery_mask = speed_mask = effort_mask = 0;
                    std::cerr << "Zero velocity cleared; StepJEPA active\n";
                }
            }
        }
        remote_at = now;
        pad = r;
    }
    // State and mode check are sufficient to enter the WAIT/request loop. The
    // remote stream is checked explicitly by fresh() once the rig is armed.
    bool ready() const { return feedback && checked; }
    std::string request(int64_t now) {
        require(!pending, "missing policy response");
        pending = now;
        asked = stage;
        asked_generation = generation;
        // Keep the session latched when the event-driven controller is idle,
        // but do not keep a nonzero stick command after remote updates stop.
        const bool fresh = recovery == Recovery::None && remote_at && now - remote_at < 100*ms;
        const float lx = fresh ? pad.lx() : 0.f;
        const float ly = fresh ? pad.ly() : 0.f;
        const float rx = fresh ? pad.rx() : 0.f;
        std::ostringstream out;
        out << "REQ " << ++seq << ' ' << stage << ' ' << std::setprecision(9)
            << lx << ' ' << ly << ' ' << rx;
        // G1PR3 has at most one outstanding request. Reconcile a rejected
        // action before Python constructs the next observation.
        if (discarded) {
            out << " DROP " << discarded;
            discarded = 0;
        }
        return out.str();
    }
    void reply(int64_t now, const std::string& packet) {
        require(pending && now >= pending && now - pending < POLICY_TIMEOUT, "late policy");
        std::istringstream in(packet);
        std::string token;
        uint64_t id = 0;
        in >> token >> id;
        const bool gate = (asked == HOLD && p.allow_policy != 2) ||
                          (asked == STAND && p.allow_policy == 2);
        const bool ready = token == "READY";
        require(in && (token == "OK" || (gate && ready)) && id == seq, "policy sequence");
        Joints candidate{};
        bool at_limit = false;
        if (asked == POLICY || asked == STAND) {
            for (size_t i = 0; i < 29; ++i) {
                const auto& l = p.joints[i];
                in >> candidate[i];
                require(in && candidate[i] >= l.lo && candidate[i] <= l.hi, "target limit");
                at_limit |= candidate[i] == l.lo || candidate[i] == l.hi;
            }
        }
        require(!(in >> token), "extra policy data");
        // A well-formed exchange completes the transport watchdog even when
        // its goal is obsolete. It cannot count as a recovery confirmation.
        replied = now;
        pending = 0;
        if (asked_generation != generation) {
            discarded = id;
            return;
        }
        accepted_seq = id;
        if (asked == POLICY || asked == STAND) {
            goal = candidate;
            if (recovery != Recovery::None) {
                zero_reply = now;
                if (!at_limit) at_limit_since = 0;
                else if (!at_limit_since) at_limit_since = now;
                else if (now-at_limit_since >= RECOVERY_SETTLE && !limit_safe)
                    block_resume("persistent target saturation with unsettled joints");
            }
        }
        // Require a fresh positive confirmation as well as a manual X edge.
        // A rejected request never carries over into a later ready window.
        walk_ready = gate && asked == stage && ready;
        if (walk_requested && (p.allow_policy == 1 || walk_ready) &&
            (stage != HOLD || policy_ready())) {
            if (stage == HOLD)
                for (size_t i = 0; i < 29; ++i) goal[i] = p.joints[i].nominal;
            stage = POLICY;
            walk_ready = false;
        }
        walk_requested = false;
    }
    bool waiting() const { return pending != 0; }
    std::optional<Command> tick(int64_t now, DriveSample* sample = nullptr) {
        require(!pending || now - pending < POLICY_TIMEOUT, "policy timeout");
        if (stage == WAIT) return std::nullopt;
        fresh(now);
        if (stage == HOLD && p.allow_policy && !ready_announced) {
            if (policy_ready()) {
                ready_announced = true;
                std::cerr << (p.allow_policy == 2 ? "Posture ready; press X for stand\n"
                                                   : "Posture ready; press X for StepJEPA\n");
            } else if (!hold_waiting_announced && now - armed >= 3500*ms) {
                size_t worst = 0;
                float ratio = 0;
                for (size_t i = 0; i < 29; ++i) {
                    const float limit = p.allow_policy ? p.joints[i].error : p.settle;
                    const float r = std::max(std::abs(measured[i] - p.joints[i].nominal) / limit,
                                             std::abs(velocity[i]) / .3f);
                    if (r > ratio) { ratio = r; worst = i; }
                }
                hold_waiting_announced = true;
                std::cerr << "Posture waiting slot=" << worst
                          << " delta=" << measured[worst] - p.joints[worst].nominal
                          << " limit=" << (p.allow_policy ? p.joints[worst].error : p.settle)
                          << " dq=" << velocity[worst] << "\n";
            }
        }
        if (p.duration > 0)
            require(now - armed < p.duration*1e9, "end of supported trial");
        auto elapsed = last ? now-last : 2*ms;
        require(elapsed > 0 && elapsed < 18*ms, "sender overrun");
        last = now;
        double u = std::clamp((now-armed) / 3e9, 0., 1.);
        float blend = float(u*u*(3-2*u));
        // Instinct sends the policy target clipped by each joint's torque
        // budget. Match that force behavior for active policy control; the
        // hard joint limits, measured speed/effort guards and angle envelope
        // during alignment/hold remain in place.
        const bool dual_stand = p.allow_policy == 2 && stage == STAND;
        const bool single_policy = p.allow_policy == 1 && stage == POLICY;
        if (sample) {
            sample->feedback_ns = feedback;
            sample->feedback_tick = filter.tick;
            sample->reply_seq = accepted_seq;
            sample->phase = stage;
            sample->zero_latched = recovery != Recovery::None;
            sample->position = measured;
            sample->velocity = velocity;
            sample->tau_est = measured_effort;
        }
        Command cmd{};
        cmd.mode_pr(0);
        cmd.mode_machine(filter.machine);
        for (size_t i = 0; i < 29; ++i) {
            const auto& l = p.joints[i];
            const bool torque_clipped = dual_stand || single_policy;
            float target = (stage == POLICY || stage == STAND) ? goal[i]
                         : initial[i] + blend*(l.nominal-initial[i]);
            if (sample) sample->requested[i] = target;
            // Shape the demand before slew limiting. A measured tracking fault on
            // the previous command still trips, even if the next goal recovers.
            if (!torque_clipped && std::abs(sent[i] - measured[i]) > l.error)
                throw std::runtime_error("feedback error slot=" + std::to_string(i));
            float margin = .9f*l.error;
            if (!torque_clipped)
                target = std::clamp(target, measured[i]-margin, measured[i]+margin);
            float step = l.rate * std::min(elapsed, 2*ms) * 1e-9;
            sent[i] = std::clamp(sent[i] + std::clamp(target-sent[i], -step, step), l.lo, l.hi);
            if (sample) {
                sample->before_rate[i] = target;
                sample->before_effort[i] = sent[i];
            }
            if (torque_clipped && blend > 0) {
                const float kp = blend * l.kp;
                const float kd = blend * l.kd;
                const float low = std::max(l.lo, measured[i] + (-l.effort + kd*velocity[i]) / kp);
                const float high = std::min(l.hi, measured[i] + (l.effort + kd*velocity[i]) / kp);
                if (low <= high) sent[i] = std::clamp(sent[i], low, high);
            }
            float e = sent[i] - measured[i];
            if (!torque_clipped && std::abs(e) > l.error)
                throw std::runtime_error("tracking error slot=" + std::to_string(i) +
                                         " rad=" + std::to_string(e));
            auto& m = cmd.motor_cmd()[i];
            m.mode(1);
            m.q(sent[i]);
            m.kp(blend*l.kp);
            m.kd(blend*l.kd);
            m.dq(0);
            m.tau(0);
            if (sample) {
                sample->target[i] = m.q();
                sample->kp[i] = m.kp();
                sample->kd[i] = m.kd();
                sample->dq_target[i] = m.dq();
                sample->tau_ff[i] = m.tau();
            }
            require(std::abs(m.kp()*e - m.kd()*velocity[i]) <= l.effort + 1e-3f,
                    "estimated PD effort");
        }
        if (stage == ALIGN && u == 1) stage = HOLD;
        cmd.crc(crc(cmd));
        return cmd;
    }
private:
    void transition(Recovery next, int64_t now) {
        ++generation;
        recovery = next;
        zero_since = now;
        zero_reply = at_limit_since = 0;
        goal = measured;
    }
    void block_resume(const char* reason) {
        // Continue the existing powered zero policy and all hard guards.
        // Do not abruptly cut torque, freeze a pose or auto-switch controllers.
        if (recovery == Recovery::Blocked) return;
        recovery = Recovery::Blocked;
        std::cerr << "Recovery failed (" << reason
                  << "); zero policy still active, re-arm disabled for session\n";
    }
    bool policy_ready() const {
        for (size_t i = 0; i < 29; ++i) {
            // Any policy-enabled session may enter at the same per-joint error
            // envelope used while its policy is active. StepJEPA-only mode uses
            // zero command to perform the final standing convergence itself.
            const float limit = p.allow_policy ? p.joints[i].error : p.settle;
            if (std::abs(measured[i] - p.joints[i].nominal) > limit ||
                std::abs(velocity[i]) >= .3) return false;
        }
        return true;
    }
    void fresh(int64_t t) const {
        const bool policy_fresh = pending
            ? (t >= pending && t-pending < POLICY_TIMEOUT)
            : (replied && t >= replied && t-replied < 40*ms);
        require(ready() && policy_fresh &&
                t >= checked && t-checked < 500*ms && t >= feedback && t-feedback < 20*ms,
                "stale mode, policy or state");
    }
    Profile p;
    Phase stage = WAIT, asked = WAIT;
    Filter filter{};
    Pad pad{};
    bool released = false;
    bool ready_announced = false;
    bool hold_waiting_announced = false;
    Recovery recovery = Recovery::None;
    uint64_t generation=0, asked_generation=0, discarded=0, accepted_seq=0;
    int64_t zero_reply=0, at_limit_since=0;
    bool limit_safe = false;
    bool walk_ready = false, walk_requested = false;
    unsigned recovery_mask = 0, speed_mask = 0, effort_mask = 0;
    int64_t switched=0, feedback=0, remote_at=0, checked=0, armed=0, replied=0, pending=0, last=0;
    int64_t zero_since = 0, safe_since = 0;
    uint64_t seq=0;
    Joints initial{}, measured{}, velocity{}, measured_effort{}, sent{}, goal{};
};
} // namespace sj

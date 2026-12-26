#pragma once
#include <array>
#include <memory>
#include <string>

namespace stepjepa {
template <int N> using Vec = std::array<float, N>;

// Same boundary as FastStepJEPARuntime.step. All matrices are row-major.
// The caller supplies the committed action at state[67:96], including on reset.
struct Frame {
    Vec<576> depth;   // 18 x 32 normalized
    Vec<99> state;    // raw WYS state, wys_rel_v1 lives in actor
    Vec<70> fpm;
    Vec<9> intrinsic;
    Vec<4> wxyz;
    Vec<3> translation;
    Vec<6> body_to_map;
};

struct Result {
    Vec<966> coarse;  // last selected projected depth, 2 x 21 x 23
    Vec<4> feet;
    Vec<483> height, support;
    Vec<299> observation;
    Vec<29> action;   // raw WYS policy output, no motor interface
};

class Runtime {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    // Empty engine means explicit CPU mode. No fallback after selecting TRT.
    Runtime(const std::string& bundle, int delay, const std::string& engine = "");
    ~Runtime();
    void reset(int delay);
    Result step(const Frame& frame);
};
}  // namespace stepjepa

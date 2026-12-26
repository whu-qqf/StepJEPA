// Only the perception and policy boundary. No DDS or motor access.
#include "runtime.hpp"
#include <cstring>
#include <cstdio>
#include <exception>
#include <type_traits>
using namespace stepjepa;
static_assert(std::is_trivially_copyable_v<Frame> && sizeof(Frame)==767*sizeof(float));
static_assert(std::is_trivially_copyable_v<Result> && sizeof(Result)==2264*sizeof(float));

extern "C" Runtime* sj_open(const char* bundle, int delay, const char* engine) noexcept {
    try { return new Runtime(bundle, delay, engine); }
    catch(const std::exception& e) { std::fprintf(stderr,"sj_open: %s\n",e.what()); }
    catch(...) {}
    return nullptr;
}
extern "C" int sj_reset(Runtime* rt, int delay) noexcept {
    try { rt->reset(delay); return 0; } catch(...) { return -1; }
}
extern "C" int sj_step(Runtime* rt, const float* x, float* y) noexcept {
    try {
        Frame f;
        std::memcpy(&f,x,sizeof f);
        auto result=rt->step(f);
        std::memcpy(y,&result,sizeof result);
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"sj_step: %s\n",e.what()); }
    catch(...) {}
    return -1;
}
extern "C" void sj_close(Runtime* rt) noexcept { delete rt; }

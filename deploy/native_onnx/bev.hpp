#pragma once
#include "runtime.hpp"

namespace stepjepa {
struct Bev {
    virtual ~Bev() = default;
    virtual void start(Vec<7728>& bev, Vec<792>& history, Result& result) = 0;
    virtual void finish(Result&) {}
};
#ifdef STEPJEPA_TRT
std::unique_ptr<Bev> open_engine(const std::string& file);
#endif
}

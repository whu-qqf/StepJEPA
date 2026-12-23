#pragma once
#include "drive.hpp"
#include "trace.hpp"
namespace sj {
// Read-only view. Inputs are emitted before invoking Drive, even if it throws.
struct Audit {
    Tap tap{"native"};
    Drive& d;
    explicit Audit(Drive& drive): d(drive) {}
    void emit(Kind kind,int64_t t,const void* ptr=nullptr,size_t n=0) noexcept {
        if (tap) tap.put(kind,t,d.sequence(),d.phase(),d.latched(),ptr,n);
    }
    void text(Kind kind,int64_t t,const std::string& s) noexcept {
        emit(kind,t,s.data(),s.size());
    }
    void state(int64_t t,const State& s) {
        const bool z=d.latched();
        emit(LOW,t,&s,sizeof(s));
        d.state(t,s);
        if (tap && z!=d.latched()) emit(TRIGGER,t,&s,sizeof(s));
    }
    void pad(int64_t t,const Pad& p) {
        emit(PAD,t,&p,sizeof(p));
        d.remote(t,p);
        if (tap) emit(STATUS,t);
    }
    void owner(int64_t t,int status,const std::string& mode) {
        int pair[2]={status,!mode.empty()};
        emit(OWNER,t,pair,sizeof(pair));
        d.owner(t,status,mode);
    }
    std::string request(int64_t t) {
        auto packet=d.request(t);
        text(REQUEST,t,packet);
        return packet;
    }
    void reply(int64_t t,const std::string& s) {
        text(RESPONSE,t,s);
        d.reply(t,s);
        if (tap) emit(STATUS,t);
    }
};
}

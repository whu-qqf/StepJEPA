#pragma once
// One producer per ring, externally serialized by the existing callback mutex.
#include "state.hpp"
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
namespace sj {
enum Kind : uint32_t { LOW=1, PAD, OWNER, REQUEST, RESPONSE, CYCLE, WRITE_OK,
    WRITE_FAILED, FAULT, EXIT, STATUS, IDLE, DISPATCH, RECEIVE, TRIGGER };
#pragma pack(push,1)
struct Event {
    uint64_t id;
    int64_t ns;
    uint32_t kind, phase;
    uint64_t seq;
    int64_t stamp;
    uint32_t zero, size;
    char data[2092];
};
#pragma pack(pop)
static_assert(sizeof(Event)==2140 && __atomic_always_lock_free(8,nullptr));
class Tap {
    uint64_t* h=nullptr;
    Event* slots=nullptr;
    size_t cap=0;
public:
    explicit Tap(const char* name) {
        auto path=std::getenv("STEPJEPA_D_TAP_V1");
        if (!path) return;
        int fd=open((std::string(path)+"/"+name).c_str(),O_RDWR|O_NOFOLLOW|O_CLOEXEC);
        struct stat st{};
        if (fd<0 || fstat(fd,&st) || st.st_size<=4096 || (st.st_size-4096)%sizeof(Event))
            throw std::runtime_error("invalid telemetry region");
        auto m=mmap(nullptr,st.st_size,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_POPULATE,fd,0);
        close(fd);
        if (m==MAP_FAILED) throw std::runtime_error("telemetry mmap");
        h=static_cast<uint64_t*>(m);
        cap=(st.st_size-4096)/sizeof(Event);
        slots=reinterpret_cast<Event*>(static_cast<char*>(m)+4096);
    }
    explicit operator bool() const {return h;}
    void put(Kind kind, int64_t stamp, uint64_t seq=0, uint32_t phase=0,
             bool zero=false, const void* data=nullptr, size_t size=0) noexcept {
        if (!h) return;
        const auto id=++h[0], w=__atomic_load_n(h+1,__ATOMIC_RELAXED);
        const auto n=w-__atomic_load_n(h+2,__ATOMIC_ACQUIRE);
        if (n>=cap) {++h[3]; return;}
        if (size>sizeof(Event::data)) {++h[4]; return;}
        auto& e=slots[w%cap];
        e.id=id; e.ns=clock_ns(); e.kind=kind; e.phase=phase; e.seq=seq;
        e.stamp=stamp; e.zero=zero; e.size=size;
        if (size) std::memcpy(e.data,data,size);
        std::memset(e.data+size,0,sizeof(e.data)-size);
        h[5]=std::max(h[5],n+1);
        __atomic_store_n(h+1,w+1,__ATOMIC_RELEASE);
    }
};
}

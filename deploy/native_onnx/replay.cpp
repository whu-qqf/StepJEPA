#include "runtime.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace stepjepa;
static_assert(sizeof(Frame)==767*4 && sizeof(Result)==2264*4);
int main(int argc,char** argv) try {
    if(argc!=4 && argc!=5) throw std::runtime_error("usage: replay BUNDLE FRAMES OUTPUT [TRT_PLAN]");
    uint16_t endian=1;
    if(*reinterpret_cast<char*>(&endian)!=1) throw std::runtime_error("little endian required");
    std::vector<Frame> frames(400);
    std::ifstream f(argv[2],std::ios::binary);
    if(!f.read(reinterpret_cast<char*>(frames.data()), frames.size()*sizeof(Frame)) || f.peek()!=EOF)
        throw std::runtime_error("invalid frame file");
    Runtime rt(argv[1],0,argc==5 ? argv[4] : "");
    std::ofstream out(argv[3],std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    using Clock=std::chrono::steady_clock;
    for(int delay : {0,1}) {
        rt.reset(delay);
        for(int i=0;i<40;++i) rt.step(frames[i]);
        rt.reset(delay);
        for(const auto& x : frames) {
            auto start=Clock::now();
            auto y=rt.step(x);
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            out.write(reinterpret_cast<const char*>(&ms),sizeof(ms));
            out.write(reinterpret_cast<const char*>(&y),sizeof(y));
        }
    }
    out.close();
    std::cout<<"REPLAY_COMPLETE "<<(argc==5?"TRT":"CPU")<<" 800\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}

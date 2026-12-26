#include "runtime.hpp"
#include "bev.hpp"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stepjepa {
namespace {
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template<class T> void finite(const T& a) {
    require(std::all_of(a.begin(), a.end(), [](float v){return std::isfinite(v);}),
            "nonfinite input or inference");
}

struct Port {
    const char* name;
    std::vector<int64_t> shape;
};

Ort::SessionOptions options() {
    Ort::SessionOptions opt;
    opt.SetIntraOpNumThreads(1);
    opt.SetInterOpNumThreads(1);
    opt.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return opt;
}

// Fixed rank, type, shape and names are checked before any inference.
struct Model {
    Ort::Session session;
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Port> in, out;
    std::vector<const char*> names_in, names_out;

    Model(Ort::Env& env, const std::string& file, std::vector<Port> inputs,
          std::vector<Port> outputs)
        : session(env, file.c_str(), options()), in(inputs), out(outputs) {
        Ort::AllocatorWithDefaultOptions allocator;
        require(session.GetInputCount()==in.size() && session.GetOutputCount()==out.size(),
                "port count");
        for (bool input : {true, false}) {
            const auto& ports = input ? in : out;
            for (size_t i=0; i<ports.size(); ++i) {
                auto name = input ? session.GetInputNameAllocated(i, allocator)
                                  : session.GetOutputNameAllocated(i, allocator);
                auto type = input ? session.GetInputTypeInfo(i) : session.GetOutputTypeInfo(i);
                auto tensor = type.GetTensorTypeAndShapeInfo();
                require(std::string(name.get())==ports[i].name &&
                        tensor.GetElementType()==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                        tensor.GetShape()==ports[i].shape, "model signature");
                (input ? names_in : names_out).push_back(ports[i].name);
            }
        }
    }

    template<class A> Ort::Value bind(A& a, const Port& port) {
        return Ort::Value::CreateTensor<float>(cpu,a.data(),a.size(),
                                               port.shape.data(),port.shape.size());
    }
    template<class A, class B> void run(A& x, B& y) {
        auto a = bind(x,in[0]), b = bind(y,out[0]);
        session.Run(Ort::RunOptions{nullptr}, names_in.data(), &a, 1, names_out.data(), &b, 1);
    }
};

struct CpuBev : Bev {
    Model model;
    CpuBev(Ort::Env& env, const std::string& root)
        : model(env,root+"/bev_sru.onnx",{{"bev",{1,8,2,21,23}},{"history",{1,8,99}}},
                {{"height",{1,21,23}},{"support",{1,21,23}}}) {}
    void start(Vec<7728>& bev, Vec<792>& history, Result& y) override {
        Ort::Value in[] = {model.bind(bev,model.in[0]),model.bind(history,model.in[1])};
        Ort::Value out[] = {model.bind(y.height,model.out[0]),model.bind(y.support,model.out[1])};
        model.session.Run(Ort::RunOptions{nullptr},model.names_in.data(),in,2,
                          model.names_out.data(),out,2);
    }
};

Vec<3> cross(const Vec<3>& a, const Vec<3>& b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}

// Each depth has its own immutable geometry. Cache its projection once on arrival.
Vec<966> project(const Frame& f) {
    const auto& K=f.intrinsic;
    auto q=f.wxyz;
    require(K[0]>0 && K[4]>0, "focal length");
    require(std::abs(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]-1)<1e-3f, "quaternion");
    Vec<3> v{q[1],q[2],q[3]};
    Vec<966> grid{};
    for (int i=0; i<576; ++i) {
        float d=f.depth[i];
        require(d>=0 && d<=1, "depth out of bounds");
        if (d==0 || d==1) continue;
        float z=d*2.5f;
        Vec<3> p{z,-((i%32+0.5f-K[2])/K[0]*z),-((i/32+0.5f-K[5])/K[4]*z)};
        auto uv=cross(v,p), uuv=cross(v,uv);
        for(int j=0;j<3;++j) p[j]=p[j]+2.f*(q[0]*uv[j]+uuv[j])+f.translation[j];
        finite(p);
        float ix=std::nearbyint(p[0]/0.05f+16.f), iy=std::nearbyint(p[1]/0.05f+10.f);
        if(ix<10 || ix>=33 || iy<0 || iy>=21) continue;
        int k=int(iy)*23+int(ix)-10;
        float h=std::clamp(p[2],-1.5f,0.5f)+0.5f;
        grid[k]=grid[k+483] ? std::max(grid[k],h) : h;
        grid[k+483]=1;
    }
    return grid;
}

void patches(const Frame& f, Result& y) {
    auto& a=y.observation;
    std::copy(f.state.begin(),f.state.end(),a.begin());
    for(int side=0;side<2;++side) {
        const float x=y.feet[2*side], z=y.feet[2*side+1];
        const auto& m=f.body_to_map;
        const float cx=std::nearbyint((x*m[0]+z*m[1]+m[2]+0.30f)/0.05f);
        const float cy=std::nearbyint((x*m[3]+z*m[4]+m[5]+0.50f)/0.05f);
        require(std::isfinite(cx) && std::isfinite(cy),"anchor");
        int base=99+side*51;
        a[base]=x; a[base+1]=z;
        for(int j=0;j<49;++j) {
            // np.meshgrid(indexing="ij") varies dy fastest in the flattened patch.
            float col=cx+(j/7-3), row=cy+(j%7-3);
            if(col<0 || col>=23 || row<0 || row>=21) continue;
            int k=int(row)*23+int(col);
            a[base+2+j]=std::clamp(-y.height[k]-0.5f,-1.f,1.f);
            a[201+side*49+j]=y.support[k];
        }
    }
}
}  // namespace

struct Runtime::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"stepjepa"};
    Model actor, foot;
    std::unique_ptr<Bev> bev;
    struct Sample { Vec<966> projection; Vec<99> state; };
    std::array<Sample,37> ring{};
    Vec<70> previous{};
    Vec<7728> grid{};
    Vec<792> history{};
    int delay=0, next=0, used=0;
    bool failed=false;

    Impl(const std::string& root, const std::string& engine):
        actor(env,root+"/actor.onnx",{{"observation",{1,299}}},{{"action",{1,29}}}),
        foot(env,root+"/foothold_predictor.onnx",{{"fpm",{1,70}}},{{"feet",{1,4}}}) {
        if(engine.empty()) bev=std::make_unique<CpuBev>(env,root);
        else {
#ifdef STEPJEPA_TRT
            bev=open_engine(engine);
#else
            throw std::runtime_error("TensorRT backend not compiled");
#endif
        }
    }

    Result step(const Frame& f) {
        require(!failed, "recreate runtime after inference failure");
        require(std::fegetround()==FE_TONEAREST, "rounding mode");
        finite(f.state); finite(f.depth); finite(f.fpm); finite(f.intrinsic);
        finite(f.translation); finite(f.wxyz); finite(f.body_to_map);
        ring[next]={project(f),f.state};
        auto lag=[&](int n)->const Sample& {return ring[(next+37-std::min(n,used))%37];};
        for(int j=0;j<8;++j) {
            int offset=35-j*5;
            const auto& d=lag(offset+delay).projection;
            const auto& s=lag(offset).state;
            std::copy(d.begin(),d.end(),grid.begin()+j*d.size());
            std::copy(s.begin(),s.end(),history.begin()+j*s.size());
        }
        Result y{};
        y.coarse=lag(delay).projection;
        if(!used) previous=f.fpm;
        failed=true;
        bev->start(grid,history,y);
        foot.run(previous,y.feet);
        bev->finish(y);
        finite(y.feet); finite(y.height); finite(y.support);
        patches(f,y);
        actor.run(y.observation,y.action);
        finite(y.action);
        previous=f.fpm;
        next=(next+1)%37;
        used=std::min(36,used+1);
        failed=false;
        return y;
    }
};

Runtime::Runtime(const std::string& root,int delay,const std::string& engine)
    : impl(std::make_unique<Impl>(root,engine)) { reset(delay); }
Runtime::~Runtime()=default;
void Runtime::reset(int delay) {
    require(delay==0 || delay==1,"invalid depth delay");
    impl->delay=delay;
    impl->used=impl->next=0;
}
Result Runtime::step(const Frame& f) {return impl->step(f);}
}  // namespace stepjepa

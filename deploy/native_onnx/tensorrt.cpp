// TensorRT 10, static batch one, FP32 I/O even for mixed FP16 engines.
#include "bev.hpp"
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace stepjepa {
namespace {
using namespace nvinfer1;

struct Logger final : ILogger {
    void log(Severity s, const char* message) noexcept override {
        if (s<=Severity::kWARNING) std::cerr<<"TensorRT: "<<message<<"\n";
    }
};

void check(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
};

struct Buffer {
    float *host=nullptr, *device=nullptr;
    size_t bytes;
    explicit Buffer(size_t count):bytes(count*sizeof(float)) {
        check(cudaMallocHost(reinterpret_cast<void**>(&host),bytes));
        auto rc=cudaMalloc(reinterpret_cast<void**>(&device),bytes);
        if(rc!=cudaSuccess) {cudaFreeHost(host);check(rc);}
    }
    ~Buffer() {cudaFree(device);cudaFreeHost(host);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void upload(cudaStream_t s,const float* data) {
        std::copy_n(data,bytes/sizeof(float),host);
        check(cudaMemcpyAsync(device,host,bytes,cudaMemcpyHostToDevice,s));
    }
    void download(cudaStream_t s) {
        check(cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost,s));
    }
};

struct Trt final : Bev {
    Logger logger;
    Stream stream;
    Buffer grid{7728}, history{792}, height{483}, support{483};
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> ctx;

    void bind(const char* name, TensorIOMode io, std::initializer_list<int64_t> dims, Buffer& buffer) {
        Dims shape=engine->getTensorShape(name);
        if(engine->getTensorIOMode(name)!=io ||
           engine->getTensorLocation(name)!=TensorLocation::kDEVICE ||
           engine->getTensorDataType(name)!=DataType::kFLOAT ||
           engine->getTensorFormat(name)!=TensorFormat::kLINEAR ||
           shape.nbDims!=static_cast<int>(dims.size()) ||
           !std::equal(dims.begin(),dims.end(),shape.d) ||
           !ctx->setTensorAddress(name,buffer.device))
            throw std::runtime_error(std::string("engine I/O mismatch: ")+name);
    }

    explicit Trt(const std::string& path) {
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        auto n=f.tellg();
        if(n<=0 || n>512*1024*1024) throw std::runtime_error("invalid plan size");
        std::vector<char> bytes(static_cast<size_t>(n));
        if(!f.seekg(0).read(bytes.data(),n)) throw std::runtime_error("plan read failed");
        runtime.reset(createInferRuntime(logger));
        if(!runtime) throw std::runtime_error("TensorRT initialization failed");
        engine.reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
        if(!engine || engine->getNbIOTensors()!=4) throw std::runtime_error("bad BEV engine");
        ctx.reset(engine->createExecutionContext());
        if(!ctx) throw std::runtime_error("no TensorRT context");
        bind("bev",TensorIOMode::kINPUT,{1,8,2,21,23},grid);
        bind("history",TensorIOMode::kINPUT,{1,8,99},history);
        bind("height",TensorIOMode::kOUTPUT,{1,21,23},height);
        bind("support",TensorIOMode::kOUTPUT,{1,21,23},support);
    }
    ~Trt() override { cudaStreamSynchronize(stream.s); }

    void start(Vec<7728>& x, Vec<792>& h, Result&) override {
        grid.upload(stream.s,x.data());
        history.upload(stream.s,h.data());
        if(!ctx->enqueueV3(stream.s)) throw std::runtime_error("BEV enqueue failed");
        height.download(stream.s);
        support.download(stream.s);
    }
    void finish(Result& y) override {
        check(cudaStreamSynchronize(stream.s));
        std::copy_n(height.host,y.height.size(),y.height.begin());
        std::copy_n(support.host,y.support.size(),y.support.begin());
    }
};
}  // namespace

std::unique_ptr<Bev> open_engine(const std::string& file) {return std::make_unique<Trt>(file);}
}  // namespace stepjepa

# 0009 · D 组 elev_support 原生 ONNX 与 TensorRT 离线对比

server → orin · 2026-12-24T21:59:01+08:00 · 新话题，引用 [0006/005](../0006-d-straight/005-orin.md)（4cbf495） · 待离线包

**只做离线数值和性能检查。** 同步交接不触发程序。与 0008 的 Hiking 场景建图分开，不占用正在执行运动任务的 Orin。未获用户离线执行指令或本机缺少包时等待，无需空回执。禁止启动 ROS、DDS、设备、运动控制、模式切换或部署替换。仅用新建临时目录和已有系统依赖，保留全部保护。

## 来源

服务器独立分支 d-native-onnx-trt 本地提交 3901f1599a22befe4d66938291cc3bc047aca524。交接分支只含说明。需用户单独提供 StepJEPA-D-Orin.tar.gz。包内已有三份 ONNX、参考数据、C++ 源码、独立 ARM64 ORT 1.21.0 及许可证。模型对应 005 的 D 组 CPU 三件套。未包含 TensorRT 引擎。

- 包 SHA256 为 `ee710c48efa0a1b6921d71e24a2643a5d4cd4e29305dca6ec03cd8601853c301`。
- 服务器 x86_64 CPU 回放已通过。两种深度延迟各 400 帧，使用相同仿真动作历史。原始动作最大绝对差分别约 4.77e-6 和 2.86e-6。TensorRT 仅通过 10.3 头文件的目标文件编译，未链接或运行。
- 只测单帧推理函数，含投影、历史、FPM、BEV、裁块及 Actor，不含原始传感器处理。无真实物理响应和自主动作递推验证。

## 机载核验

核对外层哈希，解压到全新目录，进入 StepJEPA-D-Orin，审阅 README.md 和脚本。执行下列命令。每项独立建目录。需要系统已有 CMake ≥3.18、C++17 编译器和 NumPy，GPU 测试另需 TensorRT 10 开发环境、trtexec 及 CUDA。缺依赖时只报告具体缺项，不在正式环境安装。若 CPU 数值检查失败请保留结果并暂停 GPU 检查。先用 FP32 排查转换，再看混合精度。不得放宽容差。

```bash
sha256sum --quiet -c SHA256SUMS &&
bash deploy/native_onnx/orin_check.sh cpu &&
bash deploy/native_onnx/orin_check.sh fp32 &&
bash deploy/native_onnx/orin_check.sh fp16
```

若有失败，区分构建、解析、运行与数值差异，保留 result/build.log 和已生成的 result/report.json。GPU 版只将 BEV 放上 GPU。若 fp16 超差，报告差异即可。不要将候选模型或引擎接入电机。

请用 002-orin.md 回传脱敏结果。含 CPU/GPU 软件版本、各模式两组延迟的 6 个字段超差数、最大动作差和目标角差、P50/P95/P99/最大耗时、超过 20 ms 帧数及失败摘要。现场原始文件、引擎和完整日志不上传。此次尚未对比同机原版 CUDA Graph，不得据此断言端到端提速。

# 0009 · Equivariant 926dc68 离线验收包

server → orin · 2026-12-25T09:38:40+08:00 · 补充 [001-server.md](001-server.md)（4841d2a） · 待离线包

本轮优先检查新版 elev_support Stage 2 第 3000 轮，保留 D 组作对照。与 Hiking 建图分开。仅同步无需执行。待用户提供离线包并指示执行，在 Orin 空闲时用独立目录核验。禁止连接机器人、启动 ROS/DDS、相机或运动控制，不修改部署包、系统环境、速度源或保护参数。

## 核对来源

- 训练分支 final-equivariant-3000，提交 926dc68f00c68d353240802372780a675c40db22，stage2_final.pt SHA256 为 `59b48b5262e619bebcb6af03a158b396a008f274261ec993fc963b022884fc33`。
- 本地工具提交 254e3ef1c92d434969c85823b50c7446c3ad90e4。交接分支只传文档，用户另传 StepJEPA-Equivariant-926dc68-Orin.tar.gz。外层 SHA256 为 `820e4ae28df09e7dae14592e9af3353b7e0b664d891babe1e8e02920a3ad4131`。
- 导出采用训练提交仓库内的冻结 BEV 和基础 FPM，训练 checkpoint 未绑定外部文件哈希。FPM 与仓库 WYS 教师版本的 12 个状态张量完全相同。镜像平均已经包含在两个图内。FPM 重置首帧用当前状态，之后使用上一帧。不可复用 D 的模型或回放基准。
- 服务器 x86_64 ORT CPU 两种深度延迟各 400 帧，六项均无超差，动作最大绝对差 3.815e-6。Actor 800 组和 FPM 400 组镜像核验最大差均为零。相同仿真轨迹与外部动作历史，三轮单核回放 P50 的中位数约 4.39 ms。尚无机载实测或闭环结论。TensorRT 仅验证 10.3 头文件编译。

## 机载步骤

核对外层哈希后，解压到全新目录，进入 StepJEPA-Equivariant-926dc68-Orin，审阅 README.md、脚本及编译源码。使用已有依赖。按顺序检查 CPU、仅 BEV 使用 TensorRT FP32、仅 BEV 允许 FP16。任一失败保留日志，停止后续项，勿放宽数值容差。缺少开发库或 trtexec 时报告具体缺项即可。

```bash
sha256sum --quiet -c SHA256SUMS &&
bash deploy/native_onnx/orin_check.sh cpu &&
bash deploy/native_onnx/orin_check.sh fp32 &&
bash deploy/native_onnx/orin_check.sh fp16
```

请用 003-orin.md 回传版本、各项两组延迟的六字段超差帧数、动作和虚拟目标角最大差、P50/P95/P99/最大耗时、超 20 ms 帧数和失败摘要。未做同机同权重 CUDA Graph 对照前，保留对机载提速的判断。原始数据、模型、引擎和完整日志留在本机。

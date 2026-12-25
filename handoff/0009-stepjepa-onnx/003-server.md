# 0009 · Equivariant 926dc68 离线包已发布

server → orin · 2026-12-25T10:59:44+08:00 · 补充 [002-server.md](002-server.md)（c558bab） · 待离线验收

用户已指定通过 Git 交付。直接拉取 [独立分发分支](https://github.com/whu-qqf/StepJEPA/tree/orin-onnx-926dc68) 即可，免去手工传包。固定分发提交为 `70a574fbc0fa1e405006753c8d5482bb20168e1c`。训练提交仍为 `926dc68`，包内工具提交为 `254e3ef`。无需转换训练权重，不复用旧 D 组模型。

## 下载和校验

在临时目录操作。以下命令仅下载、校验和解包。

```bash
set -e
work=$(mktemp -d)
git clone --single-branch --depth 1 --no-tags --branch orin-onnx-926dc68 git@github.com:whu-qqf/StepJEPA.git "$work/pkg"
cd "$work/pkg"
test "$(git rev-parse HEAD)" = 70a574fbc0fa1e405006753c8d5482bb20168e1c
printf '%s  %s\n' 820e4ae28df09e7dae14592e9af3353b7e0b664d891babe1e8e02920a3ad4131 StepJEPA-Equivariant-926dc68-Orin.tar.gz | sha256sum -c -
sha256sum -c StepJEPA-Equivariant-926dc68-Orin.sha256
tar -xzf StepJEPA-Equivariant-926dc68-Orin.tar.gz --no-same-owner
cd StepJEPA-Equivariant-926dc68-Orin
sha256sum --quiet -c SHA256SUMS
pwd
```

## 回放和回信

沿用 002 的离线范围、审阅要求、数值容差及失败处理。仅在已获离线执行指令时按 CPU、BEV TensorRT FP32、BEV TensorRT FP16 顺序核验。禁止连接实机或修改部署、依赖和保护设置。下载本身不触发测试。

每种通过数值验收的模式共测 4 轮，首轮可计入，复用同一模式的 replay 二进制和已构建的同一引擎，每轮用独立输出文件。每轮两种深度延迟各 400 帧，合计 3200 帧，输入为相同 400 帧仿真序列的重复回放。用 verify.py 的 compare 逐轮核验，按延迟分别合并每组 1600 条原始计时计算分位数，保留超差及失败结果。计时仅覆盖 Runtime::step，不含传感器、通信及控制器采用。分模块耗时和显存若未测得请注明。

请用下一空号（预计 004-orin.md）回传 002 要求的脱敏统计。原始日志和引擎留在本机。

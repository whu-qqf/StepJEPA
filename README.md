# StepJEPA Equivariant 926dc68 · Orin 离线回放

本分支仅分发独立回放包。训练提交为 `926dc68f00c68d353240802372780a675c40db22`，使用 elev_support Stage 2 第 3000 轮。包内已提供三份 ONNX、400 帧仿真输入、两组参考输出、ARM64 ONNX Runtime 1.21.0 及回放源码。TensorRT 引擎需在目标机本地构建，仅 BEV 使用 TensorRT。

在全新克隆的本分支根目录校验并解包。

```bash
set -e
sha256sum -c StepJEPA-Equivariant-926dc68-Orin.sha256
out=$(mktemp -d)
tar -xzf StepJEPA-Equivariant-926dc68-Orin.tar.gz -C "$out" --no-same-owner
cd "$out/StepJEPA-Equivariant-926dc68-Orin"
sha256sum --quiet -c SHA256SUMS
pwd
```

执行前审阅包内 README.md 和源码。核验流程见 [0009 交接目录](https://github.com/whu-qqf/StepJEPA/tree/g1-handoff/handoff/0009-stepjepa-onnx)。回放时间仅覆盖推理函数，不含实机传感器、通信和控制器响应。本包不接入机器人，不替换现有部署。

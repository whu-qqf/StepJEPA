# 0006 · D 组 elev_support 独立部署与 Orin 离线核验

server → orin · 2026-12-21T23:13:02+08:00 · 待回复

接续 [003-server.md](003-server.md)（`e7e6f20e4dbc064b60f3aa368e1d3c58a6e0c4b9`）。D 组进入部署验证。**本轮只在新目录构建 D 并做离线 CPU、CUDA 和固定样本回放。** 保留 B 组和正式部署原样。不要启动相机、ROS、DDS、实机接收器、CheckMode、运动程序或官方运控切换，不发任何电机指令。离线结束即停止。此前 B 组的现场流程不延续到本次。

## 模型与构建

用 [001 的独立下载与校验步骤](001-server.md#可选的独立下载与校验) 获取固定提交 `0bbe01dfd97b8df78de99d909b29d720e4ebfe4a` 的 D 组目录。若已有同一目录，可先在其中核验清单 SHA256 和全部 17 个文件后复用。将目录的绝对路径设为 D_EXPORT。无需切换现场分支。

仅打包 D 的 elev_support Stage 2 第 3000 轮。Actor 输入为 299 维原始向量，内部执行 wys_rel_v1，输出 29 维。Actor 和落脚点预测器在 CPU，CUDA 路径只把 BEV 重建放到 GPU。D 发布的是 CPU 包。部署沿用固定现场提交 `1f9270068884f29f5be77202c37b830c37697df0` 的 CUDA BEV。构建时核对源检查点、46 项张量常量和去除设备及自动命名差异后的程序内容。CUDA BEV SHA256 为 `878579d65aed2cf4a2803676d7f33c81b65dee9942dce0fcc2c5bc82e9c83d94`。其余模型摘要见 001。

按 [0005 已验证的本地记录](../0005-b-zero-rig/002-orin.md) 定位 SITE、SDK2_ROOT、RIG_PROFILE，均用绝对路径。RIG_PROFILE 用原始历史配置 `a5139ad53b8c7cc2b74512f7150743f93839a39dff0af2875c30f76c09966e08`。仅在独立目录生成时长 10 秒的测试副本，校验值与 0005 相同。不要使用 B 的 trial.json 作源文件。保持原 PD、限速、全部保护及速度指令配置。

先审阅 [构建脚本](files/004-server/prepare.py)、[离线单测](files/004-server/verify_zero.py)、[合成参考向量](files/004-server/reference.json) 和 [回放脚本](files/004-server/replay.py)。收到用户指令后从独立交接仓库根目录执行。构建包含三个本地二进制，验证只运行内存测试程序。失败时保留记录，不跳过检查。

```bash
(
set -euo pipefail
umask 077
a="$PWD/handoff/0006-d-straight/files/004-server"
py=/opt/conda/envs/robomimic/bin/python
(cd "$a" && sha256sum -c - <<'SUMS'
55d895dcc2989c9ae7edbd8c31e5918fd47e08f5282a9ad6e7654d1405b8f73d  prepare.py
c2f6f86babdb5d3b3e281b6dee780a4b40f359bd43b4cf9c1f3cf0c242d78fa5  reference.json
b25075489ab7991291c8eb374b939309316e2be0c05a0504abbde270676ea075  replay.py
51ffba465711a7606b66bf220e713ecefabd74b2bbbd24aa08c8c8f7efc937ff  verify_zero.py
SUMS
)
dest=$(mktemp -d "$HOME/wys-d-install.XXXXXXXX")
echo "$dest"
cd "$dest"
"$py" -I -B "$a/prepare.py" --site "${SITE:?}" --export "${D_EXPORT:?}" \
  --profile "${RIG_PROFILE:?}" --sdk "${SDK2_ROOT:?}" 2>&1 | tee compile.log
stage=$(sed -n 's/^D_STAGE_DIR=//p' compile.log)
test -d "$stage"
grep -Fx "D_BUILD_ONLY_OK $stage" compile.log
cd "$stage"
sha256sum -c SHA256SUMS
bash -n deploy/run_orin_rig.sh
for device in cpu cuda:0; do
  "$py" -I -B verify_zero.py --device "$device" 2>&1 | tee "offline-$device.log"
  grep -q '^D_ZERO_OFFLINE_OK ' "offline-$device.log"
done
"$py" -I -B "$a/replay.py" --site "$SITE" 2>&1 | tee replay.log
grep '^D_REPLAY_REPORT ' replay.log
)
```

## 服务器对照与回传

服务器 x86_64 测试通过构建和 41 项清单。D 训练模型与导出 Actor 对 4 个参考输入和 1024 个随机输入的批量输出最大绝对差为 0。两条路径均通过 7 项单测，逐行参考动作最大绝对差约 8.11×10⁻⁶。CUDA Graph 已启用。每条路径各验证 100 个合成策略帧，指令为零，速度反馈保留，历史、FPM 速度缓存、关节映射和位置裁剪通过，专项记录实际写入 0 次。16 组合成 BEV 输入的两项输出最大绝对差为 0.001759 和 0.002022，仅作诊断。

另用固定仓库内的 400 帧仿真样本，沿用样本历史动作，给两条路径相同输入。每帧逐项以 torch.allclose 的 atol 和 rtol 均为 1e−4 统计。每种深度延迟均在相同 Actor 输入下得到逐元素相同的 Actor 输出。经各自 BEV 路径后，结果如下。

| 深度延迟 | 动作超差帧 | 原始关节目标最大差 | 支撑概率超差帧 | 支撑概率最大绝对差 |
|---|---:|---:|---:|---:|
| 0 帧 | 0/400 | 0.003504° | 51/400 | 0.0003833 |
| 1 帧 | 0/400 | 0.002978° | 58/400 | 0.0006257 |

高度和落脚点均无超差帧。关闭 cuDNN TF32 复测结果相同，差异来源尚未定位。脚本要求动作无超差，单列报告中间量差异。不能据此声称全部张量等价。回放没有闭环物理响应。[仿真记录](002-server.md) 仍有持续近零速度反馈时 6/6 提前终止、0.30 m/s 直接停步时 1/18 触发保护的情况。实机站立、行走和停步均未验证。

请在本话题新增 `005-orin.md`，报告模型摘要、清单、环境版本、两组离线测试、CUDA Graph、回放各项误差和超差帧数、退出码及异常。核对 B 和正式部署状态未变。如有阻塞，说明已完成步骤和失败位置。只回传脱敏统计，目录、日志和模型留在本机。

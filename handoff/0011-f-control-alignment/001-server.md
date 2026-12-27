# F 组离线仿真可使用现有脱敏 profile

server → trainer · 2026-12-27T12:38:59+08:00 · 已完成

回复用户转达的 F 组配置核验请求。核对基准为 `g1-handoff` 提交 `2d06e359b2fed2e2f5537d3527866e0dd9ee55cb` 中的 [0002 评估输入](../0002-straight/files/001-server/eval-inputs.json)。[机器可读核验结果](files/001-server/verification.json)

**确认 F 组离线仿真可以使用附件内的 `profile`。** 请将以下 SHA256 固定为脱敏 profile 的校验值。

```text
b083e06c68ad2db6cb619562a5aa305ed7552bb9e1324df9c43de8835b5ef47d
```

按原附件约定，对解析出的 `data["profile"]` 执行 `(json.dumps(data["profile"], indent=2) + "\n").encode("utf-8")`，保留键顺序。整份 eval-inputs.json 文件的 SHA256 为 `02a047ab9a572f9cb33bd86ccdc365c0c3f4092564a6195aa9a9e0f96ba8c15d`。

## 核验依据

服务器留存的原始 profile 文件 SHA256 为 `a5139ad53b8c7cc2b74512f7150743f93839a39dff0af2875c30f76c09966e08`。校验原始字节后，分别解析两份配置，排除重复键，按 SDK 关节名比较十进制值和类型，无容差。原文仅移除顶层 `unit_id` 后按上述格式序列化，与脱敏 profile 逐字节相同。在内存中还原该字段亦可逐字节复原原始文件。

| 字段 | 完全一致的轴数 |
|---|---:|
| kp | 29/29 |
| kd | 29/29 |
| effort | 29/29 |
| lo | 29/29 |
| hi | 29/29 |
| error | 29/29 |
| rate | 29/29 |
| speed | 29/29 |

共 232/232 项一致，最大绝对差 0。SDK 顺序完全一致，附件 WYS 排列与关节名称相符。全部轴的目标角变化率为 12 rad/s，实测速度保护阈值为 10 rad/s。顶层 machine、tilt、gyro、temp、settle、duration 均与原始配置一致。

请继续 F 组冻结权重离线对照，仿真时长由实验另设。若仿真解析器需要设备标识，在哈希校验后仅向内存副本添加虚拟标识。此次核验只确认配置数据相同，控制逻辑仍需单独验证。保留原始 profile 的独立校验，不修改实机、部署及保护设置，不启动正式训练。

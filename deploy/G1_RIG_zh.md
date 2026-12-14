# StepJEPA G1-29 支撑台控制原型

仅用于实验室内有独立机械承重、现场急停与合格操作人员的调试。路径从完整仓库根目录算起。机载端为 Orin，使用原装头部深度相机、外部骨盆里程计与原装遥控器。无 MANA 依赖。

**当前未在实机、Orin 或真实 ROS 2 话题上验证。** `deploy.orin_shadow` 与 `deploy/package_orin.sh` 仍然只读。本原型单独构建，姿态对齐阶段已经会给电机发指令。不要在无支撑或载人环境运行。断流、超时、松键及进程退出只会停止后续写入，无法保证固件立即撤力、制动、维持平衡或自动交回控制权。任何一次停发都有倒地风险。独立急停和承重装置必须在软件之外有效。

## 1. 不接机器人也能验证的部分

先按 `deploy/G1_ORIN_zh.md` 安装工作站依赖和 MuJoCo 模型，准备与 CPU 架构匹配的宇树 SDK2 源码。以下命令不会启动电机发布器。

```bash
cd /workspace/StepJEPA
# SDK2_ROOT 指向含 include/unitree、thirdparty 和 CMakeLists.txt 的 SDK 根目录
cmake -S deploy/sdk2 -B outputs/rig -DSDK2_ROOT="$SDK2_ROOT" \
  -DCMAKE_BUILD_TYPE=Release -DSTEPJEPA_MOTION=ON
cmake --build outputs/rig -j2
python -m deploy.rig template > outputs/rig/profile.blank.json
PYTHONPATH="$PWD/stepjepa:$PWD" python -m unittest discover -s stepjepa/tests -p test_rig.py -v
```

检查测试结果。未指定站立权重时，双策略仿真将显示 skipped，不计作通过。原生测试只构造内存消息，测试程序没有任何 DDS 通道。MuJoCo 使用独立的仿真参数，先在合成反馈中测试遥控、对齐与保持，然后从仿真默认姿态开始平地闭环。每 20 ms 用实际网络计算一次动作，每 2 ms 更新一次关节、IMU、估算力矩及目标。测试不包含实机接管瞬间的负载变化、DDS 时序或 Orin 调度。

本机一次仿真中，0.6 m/s 指令下 8 s 前进 4.420 m，末帧骨盆高度 0.778 m。400 组动作中的 11,600 个单关节目标有 240 个触及 Python 位置裁剪。这个计数不含 C++ 的误差约束和速率限制。不能据此判定实机增益、步态或上下楼能力。

### 可选的 Hiking 站立与 StepJEPA 行走切换

用同一条 SDK2 发送链路，保留原有状态校验、限位、跟踪误差保护与使能逻辑。额外依赖支持 CPU 的 ONNX Runtime。仓库内 `deploy/stand_onboard.zip` 已包含 InstinctLab 的站立 Actor、深度编码器、原始导出配置和校验清单。可直接加载，无需解压。适配器校验两份 ONNX 的 SHA-256，避免误用同形状的 Parkour 权重。只读 Orin 便携包不包含站立策略。

工作站可在编译后运行以下离线回归。检查 `test_stand_archive` 和 `test_stand_walk_stand` 是否为 OK。若需与外部原始导出核对，后一个测试也支持用环境变量 `STEPJEPA_STAND_DIR` 指向包含 `exported/` 的路径。

```bash
unset STEPJEPA_STAND_DIR
python -c 'from deploy.stand import verified_weights; print(list(verified_weights()))'
python -c 'import onnxruntime as ort; print(ort.__version__)'
PYTHONPATH="$PWD/stepjepa:$PWD" python -m unittest discover -s stepjepa/tests -p test_rig.py -v
```

- `deploy/stand.py` 按站立策略的 29 个关节名重排输入输出，并对三个腰部轴做双向符号转换。用骨盆姿态、角速度和腰部三关节运动合成躯干 IMU。仿真中逐个策略步与 MuJoCo 躯干坐标系的角速度交叉检查。
- 站立策略的 896 维输入由 8 帧按观测项分组的本体历史和 128 维视觉特征组成。按原站立策略将零深度送入编码器并缓存其输出，站立速度条件始终为零。StepJEPA 继续使用真实相机与骨盆里程计。主动站立期间也必须保证两套策略的观测完整。
- 两个网络以各自的默认角和动作缩放解码。以关节角为单位做平滑插值，再经原来的位置、跟踪误差和速率约束。上一时刻混合目标在限位之前分别转回两套动作空间，切换时保留各自的历史。
- 测试中用 MuJoCo 各电机额定仿真限值、实测关节角与角速度，计算 Hiking 的 PD 反算区间，统计它对原控制链最终目标会做多少次额外裁剪。只比较同状态下的数值，没有修改真实控制器的力矩保护。

在平地以 0.6 m/s 指令测试三次，仿真每次 8 s，1.5 s 切入行走策略，2 s 开始给前进指令。5.16 s 的测试在发出返回站立请求时仍有一个周期的摇杆前推。下表中前冲为请求后沿世界 X 轴的最大增量，速度为最后 0.5 s 的水平速率均值。倾角为 50 Hz 采样得到的全程骨盆倾角峰值。

| 请求返回时刻 | 最大前冲 | 倾角峰值 | 末段速度 |
|---|---:|---:|---:|
| 5.00 s | 0.177 m | 8.60° | 0.0027 m/s |
| 5.16 s | 0.188 m | 9.25° | 0.0040 m/s |
| 5.32 s | 0.189 m | 8.72° | 0.0122 m/s |

在三次运行中，按每个关节每个 2 ms 控制步统计，未经约束的目标分别有 43、43、53 次估算 PD 力矩超过仿真限值。原控制链约束后，反算裁剪均未进一步改变最终目标。仅验证了这三条确定性轨迹。未测行走过程中斜坡、台阶边缘、转向、硬件延迟与外力干扰下的策略切换。

## 2. 控制链与控制权

- `deploy/rig.py` 先启动只读 `stepjepa_state`，使用本机系统时间对齐机载相机、骨盆里程计和 SDK2 状态。必须提供实测的头部外参。禁止以静止零速度替代里程计。连续 40 帧观测及推理各自用时低于 20 ms 才启动原生控制进程。
- `deploy/sdk2/motion.cpp` 在 SDK2 domain 0 订阅 `rt/lowstate` 与 `rt/wirelesscontroller`。独立线程轮询 MotionSwitcher 的 CheckMode。查询异常、有活动模式或查询结果过期都拒绝发送。程序不调用 ReleaseMode 或 SelectMode，不会抢占原厂服务。
- 本机同一网络命名空间只允许一个此类发送进程。该锁无法排除别的程序或另一台电脑向 `rt/lowcmd` 发送数据。CheckMode 也不等价于底层写入独占权。现场必须确认网络隔离、单台目标机器人、唯一状态源和唯一发送端。
- 原生循环通过本机私有 socket 请求策略结果。每个请求只接受一个同序号响应。策略以 50 Hz 为目标，发送以 500 Hz 为目标，普通 Linux 线程没有硬实时保证。任何超时或读写异常都结束当次会话。
- `deploy/sdk2/drive.hpp` 用当前反馈中的机器型号、PR 坐标、前 29 个槽位及 HG CRC 构造 LowCmd。剩余 6 个槽位保持禁用。期望速度和前馈力矩均为零，不用 MuJoCo 补偿力矩。Python 按训练关节顺序计算 Q0 + 0.25 × action，转成 SDK 顺序后限位。历史保留原始网络动作。原生端另按当前实测角的误差预算约束目标，再限制每次变化量，检查上一目标和新目标的跟踪误差以及 PD 估算力矩。
- 本机协议没有真机硬件应答。Write 返回成功仅说明 SDK 调用成功，仍必须核验真实电机反馈。

## 3. 遥控器逻辑

这是项目自定义按键。现场需先只读核实固件按键位、方向和原厂组合键冲突。遥控器是操作输入，不能替代独立急停。

| 状态 | 输入和行为 |
|---|---|
| WAIT | 完成通信握手后，先松开全部按键并回中所有摇杆。启动时长按无效。此阶段不写电机。 |
| ALIGN | 单独按住 L1，再按 A，随后松 A 并保持 L1。关节须静止且接近标称姿态。3 s 内从实测角平滑过渡到标称姿态，增益同步从零升起。 |
| HOLD | 保持 L1 和摇杆回中。默认仅允许到这里。保持关节目标不具备自平衡能力。 |
| 单策略 POLICY | 仅指定 `--allow-policy`，未配置站立模型时，沿用原流程。HOLD 下姿态稳定后，从单独按住 L1 再按 X 进入 StepJEPA。 |
| 双策略 STAND | 同时指定 `--allow-policy` 与 `--bundled-stand`（或 `--stand-dir` 指向同版本的外部目录）时，HOLD 下姿态稳定后保持 L1，第一次按 X 进入主动站立。松开 X，保持 L1。 |
| 双策略 POLICY | 在 STAND 持续至少 1.5 s 且摇杆回中后，再按一次 X，8 个策略步内平滑转成行走。持续按住 X 不会重复切换。 |
| 双策略返回 STAND | 从单独按住 L1 再按 A，忽略摇杆请求并先给 StepJEPA 20 步零速，再用 8 步切回主动站立。按 50 Hz 约 0.56 s。此过程仍有前冲，状态提示代表切换请求，不能当作已经停稳。 |
| 结束 | 松 L1、B 或任一非白名单按键、传感器失效、异常姿态、超限或到时都会终止当次控制，无法通过重新按键恢复。 |

整个过程持续保持 L1。进入行走策略后，左杆纵向只允许前进，左杆横向控制侧移，右杆横向控制转向。回中给零速度条件，策略仍可能踏步。上述按键仅为本项目逻辑，未验证与原厂组合键的兼容性。

在 60 s 内未进入对齐会退出。开始对齐后使用配置的总时长，包含保持阶段。遥控消息间隔上限 100 ms，LowState 间隔上限 20 ms，模式检查间隔上限 500 ms。策略请求 35 ms 未完成、最近一次已响应请求的发起时间距今达到 40 ms、发送循环间隔达到 10 ms，均退出。接收时间不能识别遥控器或网桥持续重发旧值的故障。按键与心跳必须分别实测。

## 4. 实机配置和待核验项目

`template` 输出的空白 JSON 不能用于启动。不要直接复制测试、训练、仿真 PD 参数，也不要把代码中拦截明显异常值的上下界当成推荐值。缺少经现场核验的参数时继续使用只读模式。

| 配置 | 含义 |
|---|---|
| unit_id | 实验室设备标识，与 CLI 人工输入交叉检查。程序无法从这一项读取或认证硬件序列号。 |
| machine | 只读得到并核实的非零 mode_machine。必须另外确认实体为 G1 29 自由度 PR 版本。 |
| tilt, gyro, temp | 骨盆倾角上限 rad、角速率模长上限 rad/s 与电机温度门限。需按固件核实温度编码、两路有效性和 motorstate 状态语义。 |
| settle, duration | 切换前允许的标称姿态误差 rad 和支撑试验总时长 s。 |
| joints | 以 SDK 的 29 个关节名逐项配置。lo / hi 为 rad，kp / kd 为位置与速度增益，rate 为目标角速率上限 rad/s，error 为允许跟踪误差 rad，speed 为实测角速率上限 rad/s，effort 为测得和估算的力矩阈值 N·m。 |

机载端根据实际架构重新构建，不能使用工作站二进制。入口参数可用 `python -m deploy.rig supported-rig --help` 查看。该入口要求显式指定网卡、设备标识、经批准的独立配置、实测外参和支撑独占确认。先用只读手册核实深度标定、曝光时间、骨盆坐标系、帧率和同步，检查姿态、关节方向和各状态位。再由现场人员按厂家流程验证机械支撑与独立急停、原厂模式、通信中断和退出行为。优先只验证对齐与保持。上述条件未验证前不能放开策略或取消外部支撑。

参考宇树的[实机调试说明](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/README.md)、[G1 低层示例](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/g1/low_level/g1_ankle_swing_example.cpp)和[遥控按键定义](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/common/remote_controller.py)。本项目的状态机、限值、按键流程与退出策略均需独立验证。

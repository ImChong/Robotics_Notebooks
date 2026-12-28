# 机器人实时系统与部署工程（Real-Time Systems and Deployment）

**首屏导读**：

- **为谁**：已有一条能跑的反馈控制链，准备把它接到独立进程、目标板或机器人上的人。经典控制器和学习策略都适用。
- **路径**：Stage 0–2 理清数据归属、通信与时钟，Stage 3–4 验证可执行版本与时限，Stage 5 用故障回放验证接管与回退。只有电脑时可从[第一个延迟案例](#lab-n3)开始。
- **纵深路线**：[运动控制主路线](motion-control.md)的 N3。带着 [M04 关节反馈](motion-control.md#module-m04)和可运行基线进入，带着时间预算、接管记录和版本清单回到 [M08](motion-control.md#module-m08) 与 [M12](motion-control.md#module-m12)。

## 按目标选读

<a id="study-guide"></a>

- **起步**　从 M04 的反馈周期和限幅开始。读[时钟同步](../wiki/concepts/clock-synchronization-algorithms.md)，分别从任务释放、传感采样算到驱动收到动作。
- **任务选读**　先用 CPU 做[虚拟时钟回放](#lab-n3)（T3），找出发送准时却已过期的动作。Stage 5 验证接管与版本回退，未授权或过期指令生效一次就算失败。
- **研究复现**　从同步等待读到[多频率策略](../wiki/entities/paper-asynchronous-robot-policies.md)。用相同负载序列、传输时延和有效期，异步发送减少响应超时后，会增加多少观测过期和跟踪误差？
- **带回主线**　补齐 M03 后将逐拍时序和接管日志交给 [M08](motion-control.md#module-m08)，T4 按目标板、台架或整机分开报告，虚拟时钟只验证逻辑。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>进程内控制链<br/><em>对象寿命 · 线程</em>"]
  S1["<b>Stage 1</b><br/>ROS 2 通信<br/><em>坐标 · 录包 · QoS</em>"]
  S2["<b>Stage 2</b><br/>时限与数据年龄<br/><em>时钟 · 队列 · 回放</em>"]
  S3["<b>Stage 3</b><br/>可执行版本<br/><em>编译 · 导出 · 核对</em>"]
  S4["<b>Stage 4</b><br/>调度与总线<br/><em>优先级 · 驱动反馈</em>"]
  S5["<b>Stage 5</b><br/>在环验证<br/><em>接管 · 回退 · 授权</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5
  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

控制循环每 10 ms 准时发包，驱动收到的动作却来自 31 ms 前的观测。问题出在哪一拍？先追一条消息从传感器到执行器的全过程，再看统计量。

- **先修**　完成 [M04](motion-control.md#module-m04)，能在已有闭环里修改反馈增益、采样周期和限幅。没有自备控制器时，先用下面的单轴模型。

- **工程出口**　按[五级验收](motion-control.md#practice-evidence)提交 T1 接口图、T2 可复跑程序与边界测试、T3 闭环扰动和故障恢复记录。用自己的控制链替换教学模型时，重新确定时限和保护条件。接到硬件后再分设备提交 T4。
- **科研出口**　从 Stage 2 提出调度假设，在 Stage 4–5 固定计算预算、独立留出负载，做 T5 消融与失败分析。纯仿真结论标明 T3＋T5 的适用范围。
- **回主线**　进入 M08 前补齐 [M03 观测与时钟标定](motion-control.md#module-m03)。[D23 仿真到真机迁移](depth-sim2real.md#lab-d23)检查模型与真实行为的差距，这里逐拍核对生效时间、单位、版本与控制权。硬件拓扑、布线和供电见 [D06](depth-humanoid-hardware-design.md)。

<a id="lab-n3"></a>

### N3 共用实验 · 找到准时发出却已经过期的动作

从仓库根目录运行[软件在环示例](../examples/roadmap/realtime.py)。只需 CPU 和 Python 3.10 或更高版本的标准库。

```bash
python3 examples/roadmap/realtime.py --out runs/roadmap/n3
```

先看 `summary.json` 的四组统计，再查 `timing.csv` 的逐拍记录。`events.csv` 是 Stage 5 要复核的两段独立故障记录。

虚拟速度执行器从 0 m 跟踪 1 m 目标。控制律为 `u = clip(3 × (1 − x), −2, 2)` m/s，位置每 1 ms 按实际保持的速度积分。每 10 ms 生成一次任务，单个计算线程按到达顺序处理全部 100 拍，独立总线用 1 ms 送达，送达即生效。同步模式等待本拍计算完成，异步模式在释放时取已经完成的最新结果。异步首拍无结果，速度保持为零。

四组都消耗 **540 ms 虚拟计算时间**。平稳组循环使用 5、6、5、6、5 ms，突发组每 20 拍含一次 24 ms 和一次 15 ms 的长任务。两种模式使用逐拍相同的计算耗时。响应 **大于 10 ms** 记超期，年龄 **达到 20 ms** 即过期。驱动拒绝过期动作，在两次送达之间也按原采样戳撤销过期指令。速度归零只适用于这个理想模型。

| `summary.json` 中的工况 | 响应 P99 / 最大值（ms） | 年龄 P99 / 最大值（ms） | 超期拍数 / 总拍数 | 过期拍数 | 1 s 末位置绝对误差（m） |
|---|---|---|---|---|---|
| `steady.sync` | 7 / 7 | 7 / 7 | 0 / 100 | 0 | 0.0510 |
| `steady.async` | 1 / 1 | 11 / 11 | 0 / 100 | 0 | 0.0692 |
| `sync` 突发 | 25 / 25 | 25 / 25 | 20 / 100 | 5 | 0.0778 |
| `async` 突发 | 1 / 1 | 31 / 31 | 0 / 100 | 20 | 0.1223 |

P99 取升序第 `ceil(0.99 × n)` 项。响应计全部拍，年龄仅排除异步首拍的空值，仍计入过期样本。表中“过期拍数”只数送达时已经过期的动作。即使平稳异步组这一项为零，首条有效指令在 11 ms 送达、20 ms 失效，下一条在 21 ms 送达，中间仍有 1 ms 的零速间隔。按以下顺序核对结果。

1. 打开 `timing.csv` 的两组突发记录。对比 `mode`、`tick`、`work_ms`，确认只改变调度。`ready_ms` 属于本拍任务，`selected_tick` 标记实际选中的任务，`send_ms` 表示总线送达时刻。
2. 找到 `async` 的第 6 拍（从 0 编号）。第 4 拍从 40 ms 忙到 64 ms，60 ms 时只能选第 3 拍。送达时间 61 ms，`response_ms = 61 − 60 = 1`，`age_ms = 61 − 30 = 31`。核对 `missed=False`、`stale=True`、`applied=False`。
3. 在 `sync` 的第 5 拍找出相反情况，解释为什么超期仍能生效。复算末端误差，注意两次送达之间的指令失效时间。

**验收**　原配置的计数与时延应和上表一致，位置误差与表中舍入值之差不超过 0.0001 m，过期动作生效次数为零。核对 Stage 5 的两次保护回放，再修改队列或保持策略，以相同负载复测，报告改善和代价。

---

## Stage 0 C++ 生命周期与线程

### 前置知识

会构建、运行一个 C++ 程序，读得懂 M04 的测量、反馈与限幅。先用模拟驱动，保留单线程参考实现。

### 核心问题

控制线程读位置时，另一线程能否覆盖同一帧里的速度？停止应用时，还有谁能向驱动写指令？

### 推荐做什么

1. 把一次循环拆成读取、计算、校验、写入。写出每个缓冲区的所有者、有效期、唯一写入者和超时动作。用含序号、采样时间、单位与有效位的完整快照跨线程传递。
2. 在启动前分配有界缓冲区。让非实时线程写日志，控制线程只写固定大小的记录。故意拖慢日志消费者，统计溢出次数，检查控制线程是否被阻塞。
3. 在模拟读写中途发出停止请求。先禁止新命令，确认保护控制已接管，再停止并等待工作线程退出，最后释放驱动。用线程检查工具复跑竞争用例，另在无插桩构建上测时。

### 推荐读什么

- [ros2_control](../wiki/entities/ros2-control.md)　沿 Controller Manager 的读取、更新、写入顺序标明资源归属。
- [实时运控中间件配置指南](../wiki/queries/real-time-control-middleware-guide.md)　先检查动态分配、锁和日志对热路径的影响。

### 学完输出什么

交一张对象与线程图，以及正常退出、缓冲区满、读到半帧三项测试。任何混合序号的帧都应被拦截，释放驱动后写入次数必须为零。

---

## Stage 1 ROS 2 消息、坐标树与回放

### 前置知识

已有单线程参考输出，能把位置、速度与控制量换算到同一单位制。

### 核心问题

回放时工具末端偏了几厘米，如何区分坐标方向错误、采样时刻错误和回调积压？

### 推荐做什么

1. 给传感器、控制器、模拟驱动各列一行接口表。区分消息序号、采样戳、接收戳、坐标系、单位和有效期。用一个沿已知轴平移的点，检查 tf2 中从传感器到基座的变换方向。
2. 用 rosbag2 同时录状态、指令、`/tf`、`/tf_static` 和保护事件。回放到隔离的模拟命名空间，按采样时刻查变换。变换缺失时显式拒收，再试一次误用最新变换，比较首个偏差。
3. 固定发布频率与延迟序列，分别试深度 1 和深度 10 的 `KeepLast`。核对两端 QoS 兼容性，记录丢帧、重传、回调排队与样本年龄。DDS 的 deadline 事件可提示消息间隔异常，驱动是否及时生效仍要单独打点。

### 推荐读什么

- [ROS 2 基础](../wiki/concepts/ros2-basics.md)和 [QoS 官方说明](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html)　先检查发布者与订阅者配置能否匹配。
- [ROS2SmolVLA](../wiki/entities/paper-ros2smolvla.md)　找出相机输入、策略推理与笛卡尔速度命令的接口。

### 学完输出什么

交接口表、坐标树、录包及隔离回放命令。对同一序号重算一次基座坐标下的观测，注明允许误差与超差处理。

---

## Stage 2 控制周期、队列与时钟

### 前置知识

能从日志区分观测采样、计算完成与动作生效。先复跑 [N3 共用实验](#lab-n3)的同步和异步两组。

### 核心问题

控制线程不再等待推理后，动作会更新得更快吗？

### 推荐做什么

- 逐拍记录计划释放、实际开始、计算完成、发送、驱动生效、所用观测采样时刻。单机算间隔用单调时钟。跨设备保存时钟域、同步偏差上界与漂移估计，时间差落在同步误差范围内时标为无法判定。
- 把本拍响应时间定义为生效时刻减本拍计划释放时刻，把观测年龄定义为生效时刻减所用观测的采样时刻。异步循环中必须记录选中了哪一拍的结果。
- 预先约定超期、数据过期、无可用结果三种处理方式。单独记录丢弃与重复使用，不能只对成功执行的动作计时。

### 推荐读什么

- [SwiftRTC](../wiki/entities/paper-swiftrtc.md) — 对照动作缓冲余量与端到端时延，30 Hz 物理执行不等于每秒 30 次 WAM 推理。

- [时钟同步算法](../wiki/concepts/clock-synchronization-algorithms.md)与[控制频率和推理频率解耦](../wiki/concepts/control-inference-frequency-decoupling.md)。
- [Asynchronous Robot Policies](../wiki/entities/paper-asynchronous-robot-policies.md)　对比论文中陈旧语义记忆的处理和练习中的旧动作拒收，区分两者更新的信号。

### 学完输出什么

交原始时间线、四组统计、首个过期样本和一条超期但仍新鲜的样本。说明异步调度的延迟收益是否也改善了目标误差。

---

## Stage 3 控制器构建与策略导出

### 前置知识

有可冻结的参考实现与输入样本。固定初始状态、历史窗口和重置条件。

### 核心问题

部署版本速度反向时，如何定位第一个算错的通道？

### 推荐做什么

1. 传统控制器保存源码版本、编译选项与增益。学习策略保存模型、推理后端、精度、归一化统计和动作缩放。两者都记录关节顺序、方向、单位、限幅与配置摘要。
2. 用正常值、零值、限幅边界和一次重置前后的连续帧，逐层比较预处理、原始输出与驱动命令。先定绝对和相对误差容差，再看结果。误差超限时保留第一个分歧通道，禁止切换。
3. 把上一版通过检查的配置和程序一起归档。模拟候选版本把 `+0.25 m` 的位置误差映成 `−0.75 m/s`，验证监视器能识别符号反转。Stage 5 的探针用例直接注入该错误输出。

### 推荐读什么

[ONNX](../wiki/entities/onnx.md) 用于查策略导出接口。[机器人推理部署与性能剖析](../wiki/queries/robot-inference-deployment-profiling.md)用于区分构建、预热、传输与稳定运行时间；[EmbodiedPerf](../wiki/entities/paper-embodiedperf.md) 用于核对周期 release、completed-only P99、跳拍和共享 GPU 干扰，先跑 CPU stand-in 例程再验收真实策略。

[EmbodiedRT](../wiki/entities/embodiedrt.md) 给出低精度推理与参考输出的数值一致性门槛。仓库的 Jetson Thor 结果来自模型推理测试，整机控制时限仍需在目标链路上验证。

### 学完输出什么

交候选版和回退版清单、固定输入与逐项误差表。探针只覆盖所测输入，另用留出轨迹检查连续状态和重置行为。

---

## Stage 4 实时调度、总线与驱动

### 前置知识

已通过固定输入的数值核对，能从 Stage 2 的时间线分离计算和排队。

### 核心问题

推理只需 3 ms，为什么驱动可能错过 10 ms 的时限？

### 推荐做什么

1. 为采样、唤醒等待、计算、总线排队、传输、驱动刷新分别留预算。用模拟数据先试 `1 + 1 + 3 + 2 + 1 + 1 = 9 ms`。若总线排队增至 4 ms，先找出哪段队列增长，再决定调整频率或优先级。
2. 在仿真或已隔离的测试环境加入日志与通信负载，比较普通调度和有界优先级方案。记录线程亲和性、抢占、锁等待、缺页与队列峰值，检查低优先级线程持锁是否拖慢高优先级控制。
3. 选一条驱动链。CAN 记录仲裁等待与重发，EtherCAT 记录周期、工作计数器和同步偏差。把主机发送序号与驱动实际采用的序号配对，缺少生效回执时只报告到已测边界。

### 推荐读什么

[实时调度](../wiki/concepts/rtos-realtime-scheduling.md)、[CAN 总线](../wiki/concepts/can-bus-protocol.md)、[EtherCAT](../wiki/concepts/ethercat-protocol.md)与 [ROS 2 接入实现](../wiki/entities/ros2-ethercat.md)。

### 学完输出什么

交预算与实测对照表，列出工况、采样数、P99、最大值和超期比例。样本最大值只覆盖已测负载。要给出最坏响应时间保证，还需论证执行时间上界、阻塞和调度假设。

---

## Stage 5 在环验证、接管与版本回退

### 前置知识

已确定有效期、命令来源和可回退版本。先按[安全控制](depth-safe-control.md)确定对象允许的保护状态。

### 核心问题

网络恢复、旧包到达或程序回退成功后，谁有权让机器人重新运动？

### 推荐做什么

先核对 [CPU 练习](#lab-n3)的 `events.csv`。每个 `scenario` 有独立虚拟时钟。`source` 是发起者，`owner` 是事件后的控制者，`version` 是当前生效版本。两次故障都要求接管期间模拟速度为零。

| 下游用途 | 故障与接管 | 回退或重新授权 | 必须拒绝的命令 |
|---|---|---|---|
| [D02 遥操作](depth-teleoperation.md) · `teleop` | 5 ms 收到最后有效指令，25 ms 失效并接管 | 30 ms 显式授权，32 ms 新包生效 | 26 ms 的过期包，27 ms 的新鲜未授权包，31 ms 才送到的授权前样本 |
| [D23 迁移](depth-sim2real.md#lab-d23) · `rollback` | 10 ms 检出 v2 探针反向，同拍接管，11 ms 授权失败 | 12 ms 校验并切回 v1，14 ms 重新授权，16 ms 的 v1 包生效 | 13 ms 未授权的 v1 包，15 ms 残留的 v2 包 |

按 `t_ms` 排序，核查 `decision`、`stamp_ms`、`packet_version` 与 `velocity_m_s`，再读 `summary.json` 的 `teleop.passed` 和 `rollback.passed`。`takeover_ms` 分别从最后有效样本和探针失败算起，预计为 20 和 0 ms。后者表示同一虚拟时刻切换，实物还要单独测量从故障产生到检测、撤销输出、驱动确认及机械停稳的时间。

**边界测试**　虚拟时钟和采样戳均用非负整数毫秒。把包的采样戳改成 `NaN`，应收到 `reject_time`，上条指令的有效期保持不变。本地时钟无效或倒退时，按最后可信时刻记录 `invalid_clock` 并接管。收包、检查探针、重新授权前都先检查超时。若本次授权请求才发现超时，须另发一次请求。空闲时也要周期运行看门狗，才能在到期时及时接管。

| 验证范围 | 要替换的部分 | 可报告的证据 |
|---|---|---|
| [软件在环 SIL](../wiki/concepts/software-in-the-loop.md) | 控制器与被控对象均在软件中运行 | T3 时序逻辑、数值与故障回放。示例用固定耗时与注入的探针值，未测操作系统、ROS 2、总线或真实二进制切换 |
| [处理器在环 PIL](../wiki/concepts/processor-in-the-loop-sim2real.md) | 在目标处理器执行部署版本，对接模拟对象 | T4 仅覆盖已测板卡、运行时、温度与负载 |
| [硬件在环 HIL](../wiki/concepts/hardware-in-the-loop.md) | 用真实控制与接口硬件接实时仿真对象 | T4 分列已接入的接口、台架及保护回路，标明仍由仿真替代的设备 |
| 整机 | 在经过风险评估的受控条件下核验执行与保护 | T4 另交测试范围、现场接管条件、日志和未测风险 |

实机保护应独立于待测应用。失联后的制动、保持或受控停机取决于机构与风险评估。重力负载下直接清零力矩可能导致坠落。故障注入先在仿真完成，禁止直接把示例的速度或超时阈值用于设备。

### 推荐读什么

[机器人安全状态机](../wiki/concepts/robot-safety-state-machine.md)与 [Sim2Real 检查表](../wiki/queries/sim2real-checklist.md)。逐项核对进入保护、保持保护和退出保护的条件。

### 学完输出什么

- **工程**　交两条带时间戳的故障记录、回退版本、拒绝原因和首次允许生效的命令。再把断流或延迟提前一拍复测。跨模块时向 [M12](motion-control.md#module-m12) 传递回合编号、控制权和保护事件。
- **科研**　检验“保留最新待算观测能否在相同算力上限下降低年龄且不增大跟踪误差”。对照先进先出与待算槽覆盖，固定任务到达、计算资源、控制律和有效期，另报被覆盖任务数与实际耗时。分别移除覆盖与异步读取，留出独立负载轨迹，按[具身测评](depth-embodied-eval.md#lab-d27)给出配对差异、区间与反例。重放同一轨迹只检验可复现性。

## 快速入口汇总

| 阶段 | 先查什么 | 知识页入口 |
|---|---|---|
| Stage 0 | 控制线程持有哪些资源 | [ros2_control](../wiki/entities/ros2-control.md) |
| Stage 1 | 消息和坐标如何重放 | [ROS 2](../wiki/concepts/ros2-basics.md) |
| Stage 2 | 哪一拍开始使用旧观测 | [CPU 练习](#lab-n3) |
| Stage 3 | 部署版本从哪里偏离 | [推理剖析](../wiki/queries/robot-inference-deployment-profiling.md) |
| Stage 4 | 时限耗在哪一段 | [调度](../wiki/concepts/rtos-realtime-scheduling.md) |
| Stage 5 | 谁接管、何时能恢复 | [安全状态机](../wiki/concepts/robot-safety-state-machine.md) |

## 和其他页面的关系

- [M08 迁移与部署](motion-control.md#module-m08)复用生效时限与版本回退证据，还要独立完成辨识和留出验证。
- [D02 遥操作](depth-teleoperation.md)复用断流测试，换操作源后核对授权前残包。[D23 仿真到真机迁移](depth-sim2real.md#lab-d23)用同一版本清单复跑失败回合。

## 参考来源

- [ROS 2 实时编程示例](https://docs.ros.org/en/jazzy/Tutorials/Demos/Real-Time-Programming.html)与 [Linux SCHED_DEADLINE](https://docs.kernel.org/scheduler/sched-deadline.html)　查调度参数、缺页与测量边界。
- [Asynchronous Robot Policies](../wiki/entities/paper-asynchronous-robot-policies.md)和 [ROS2SmolVLA](../wiki/entities/paper-ros2smolvla.md)　分别用于理解多频率策略与机器人部署接口。
- 本页数值可用[示例源码](../examples/roadmap/realtime.py)与[定向回归测试](../tests/test_roadmap_realtime.py)复核。

# 成长路线总览

先用[项目导读](motion-control.md#project-video)看过期的观测数据怎样改变测试结果，再按[四种现有条件](motion-control.md#equipment-start)选第一次实验。已有章节书签时可继续看[原版 24 章](motion-control.md#roadmap-video)。

## 路线设计原则

- 终极目标：全栈机器人工程师
- 当前切入口：机器人运动控制算法工程师
- 当前重点：运动控制、强化学习、模仿学习、人形机器人

```mermaid
flowchart LR
  MAIN["主路线：运动控制 → 物理智能全栈<br/>(motion-control.md · L-1 至 L12)"]
  CTRL["硬件与控制<br/>PCB · 力矩电机 · 传统控制<br/>整机硬件 · 安全控制"]
  LEARN["策略学习<br/>模仿学习 · RL 运动控制 · 动作重定向<br/>跨本体迁移 · 动作生成 · 扩散与流匹配"]
  MODEL["具身模型<br/>RSI · 模型架构 · ICL · BFM<br/>智能体机器人 · VLA · WAM"]
  DATA["数据与仿真<br/>遥操作 · 机器人建模与数字孪生 · Sim2Real<br/>具身测评 · Real2Sim · 具身数据"]
  TASK["任务与应用<br/>火箭回收 · 接触操作 · 导航 · 多机协作<br/>移动操作 · 人形足球 · AI 竞速赛车 · 人形群控展演<br/>AI 竞速无人机 · 人形拳击 · 感知越障"]
  MAIN --> CTRL
  MAIN --> LEARN
  MAIN --> MODEL
  MAIN --> DATA
  MAIN --> TASK
```

## 主路线（核心）

- **[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)**（Physical AI & Robot Learning）  
  含 L−1 序言 → L0–L6 主干 → L7 出口 → L8–L12 Physical AI 扩展的完整阶段。覆盖人形运动控制的传统控制主干（LIP/ZMP → Centroidal → MPC → TSID/WBC）、RL/IL 扩展与 sim2real 实战，再向上接 Transformer / 动作生成（Diffusion · Flow Matching · DiT）/ VLA（π0 · GR00T）/ 世界模型（Cosmos），向下接 ONNX / ROS2 / 实时总线的真机部署。

第一次做项目，从[90 天路径](motion-control.md#project-90-days)开始。已有项目时，在[三种入口](motion-control.md#module-entry)中选择起点，再按 [M00–M12 先修表](motion-control.md#module-map)查漏。具备状态估计与关节反馈基础后，带一条可复跑的控制器或策略进入 [M08 迁移与部署](motion-control.md#module-m08)，从 [L6 仿真回归](motion-control.md#l6-sim2real-chain)开始。按[五级验收](motion-control.md#practice-evidence)区分仿真、台架和整机证据。

**先跑一次，再选章节。** 在仓库根目录执行 `python3 examples/roadmap/run.py`，只需 Python 3.10 以上版本和 CPU。按[样例说明](../examples/roadmap/README.md)对照正常、延迟和修复记录。三项练习共用同一套平面模型。

| 项目 | 先看什么 | 接着做什么 |
|---|---|---|
| 站住、迈步、停稳 | [观测对时](motion-control.md#module-m03)和[摆动足时序](depth-classical-control.md#lab-d05) | 对齐支撑切换和质心误差，区分运动学检查与接触实测 |
| 比较控制器 | [固定指令与初态](depth-rl-locomotion.md#lab-d15)，对照解析反馈、BC 和 PPO | [单独复跑失败](depth-sim2real.md#lab-d23)，按[配对协议](depth-embodied-eval.md#lab-d27)报告结果 |
| 按指令取物 | 先看固定基座，再查[移动取放](motion-control.md#module-m12) | 检查物体是否释放且落入目标区，复核漏抓后的重试与退出 |

### 用同一份实验结果接通两个方向

三条共用路线均有六个阶段。只有 CPU 时，先按[实验说明](../examples/roadmap/README.md#shared-labs)跑通一条，再带着同一份日志去下游验收。N1–N3 是路线编号，彼此没有先修顺序。

| 要解决的问题 | 先做哪个实验 | 两处复用 |
|---|---|---|
| 同一控制器为什么在脚滑时失稳 | [N1 状态估计与多传感器融合](depth-state-estimation.md#lab-n1) | [传统控制](depth-classical-control.md#lab-d05)查限幅，[RL 运控](depth-rl-locomotion.md#lab-d15)查冻结策略的输入 |
| 规划器绕过障碍后，什么时候可以抓取 | [N2 运动规划与轨迹生成](depth-motion-planning.md#lab-n2) | [接触操作](depth-contact-manipulation.md#lab-d10)查停稳，[移动操作](depth-loco-manipulation.md#lab-d16)查无路时的返回 |
| 控制按时响应，为什么还是要拒收动作 | [N3 机器人实时系统与部署工程](depth-realtime-systems.md#lab-n3) | [遥操作](depth-teleoperation.md#lab-d02)查接管，[Sim2Real](depth-sim2real.md#lab-d23)查版本回退 |

### 在已有路线里试做三个跨方向专题

三个专题沿用下游任务的验收条件，均可从 [CPU 样例](../examples/roadmap/README.md#elective-labs)开始。N4–N6 不另占目录编号。

| 问题 | 从哪里开始 | 结果带到哪里 |
|---|---|---|
| 同一台相机能否既找插孔又量台阶 | [N4 视觉与三维感知](depth-contact-manipulation.md#lab-n4) | 在[感知越障](depth-perceptive-locomotion.md#lab-d28)核验高差和边缘位置 |
| 已经报警，为什么物体仍会滑落 | [N5 灵巧手与触觉](depth-contact-manipulation.md#lab-n5) | 在[遥操作](depth-teleoperation.md#finger-slip)标注干预，在[模仿学习](depth-imitation-learning.md#slip-demo)筛掉无效标签 |
| 一组标定参数能适用哪些轨迹 | [N6 系统辨识与标定](depth-robot-modeling-digital-twin.md#lab-n6) | 给 [Sim2Real](depth-sim2real.md#sysid-replay)划定负载范围，在[单车实验](depth-car-racing.md#lab-d19)复用留出流程 |

## 纵深路线（按目标选其一深入）

主路线偏"先打通主干"，下列三十八条纵深路线**各自独立**，从主路线某个阶段衔接出去，可单独阅读。

<a id="reading-levels"></a>

**38 条纵深共 237 个阶段。** 目录沿用各方向代表性里程碑的时间顺序。每页开头的“按目标选读”给出三档阅读范围和返回主线的位置。

| 现在要解决什么 | 读到哪里就动手 | 最少带走什么 |
|---|---|---|
| 第一次接触这个方向 | 从“起步”列出的核心原理开始 | 用一组带单位的数据解释输入、输出和适用假设 |
| 项目卡在一个具体环节 | 直接进入“任务选读”的练习，按缺口补材料 | 交能复跑的实现、一个边界测试和一条失败记录 |
| 想检验一种方法是否更好 | 按“研究复现”核对论文与实现，把评测协议写在调参之前 | 固定任务、预算和留出数据，报告基线、改动、误差与未完成回合 |

**带回主线。** 从每页“带回主线”的模块链接返回，按[五级验收](motion-control.md#practice-evidence)标注证据。论文结果、个人复跑和实机测量分别写明。只有 CPU 时可以研究仿真中的方法差异。板上计时、部件测试和整机表现分别验收。

- [如果目标是 PCB 设计（电路基础 → 首板上电检查 → 原理图与布局 → 调试与量产）](depth-pcb-design.md) —— 从第一块板开始核对极性、供电与限流，排查故障时使用仿真或全程断电的教学板（起点：Eisler 印制电路专利，1936）
- [如果目标是遥操作（人形全身遥操作 + 手指遥操作 → 示范数据/实时接管）](depth-teleoperation.md) —— 想让人实时操控人形并采集高质量示范数据（起点：Goertz 主从机械手遥操作，1954）
- [如果目标是状态估计与多传感器融合](depth-state-estimation.md) —— 用惯导与足接触估计速度，检验滑移对控制的影响（起点：卡尔曼滤波，1960）
- [如果目标是运动规划与轨迹生成](depth-motion-planning.md) —— 生成避障轨迹，检查时序、跟踪与重规划（起点：A* 搜索，1968）
- [如果目标是火箭回收控制（动力下降制导 → 无损凸化 → 6-DoF 序列凸化 → 姿态与推力矢量 → 导航与机载求解 → 全剖面回收）](depth-rocket-landing.md) —— 想让火箭自主返回并在指定点竖直落稳（起点：Apollo 登月舱动力下降制导，1969）
- [如果目标是力矩控制电机设计（指标 → 电磁热 → FOC 力矩闭环 → 关节模组）](depth-torque-motor-design.md) —— 想把关节电机从任务指标一路做到可验收的力矩闭环模组（起点：磁场定向控制 FOC，1971）
- [如果目标是传统模型控制（LIP/ZMP → MPC → WBC）](depth-classical-control.md) —— 想系统掌握 model-based 人形控制主干（起点：ZMP 判据，1972）
- [如果目标是人形整机硬件设计（指标预算 → 机械与电气 → 通信 → 整机验收）](depth-humanoid-hardware-design.md) —— 设计整机并分别验证安全回路响应与机构停稳（起点：WABOT-1 全尺寸人形整机，1973）
- [如果目标是机器人建模与数字孪生（CAD 准备 → URDF/MJCF/USD → 物理与闭链 → 仿真三层 → 标定 V&V → SIL/HIL 数字孪生）](depth-robot-modeling-digital-twin.md) —— 想把机器人从 CAD 装配体一路做成物理可信的仿真资产与可联调的数字孪生（起点：Orlandea ADAMS 多体动力学仿真，1973）
- [如果目标是机器人实时系统与部署工程](depth-realtime-systems.md) —— 检查控制时限、指令过期、保护接管与版本回退（起点：Liu 与 Layland 实时调度，1973）
- [如果目标是安全控制（CLF / CBF / Safe RL）](depth-safe-control.md) —— 想加可证明的安全约束（起点：CLF，1983）
- [如果目标是 RSI（递归自我改进）](depth-rsi.md) —— 想让「改进机制本身」被自动改进，并把这套闭环用到真机策略上（起点：EURISKO 自改启发式，1983）
- [如果目标是接触丰富的操作任务](depth-contact-manipulation.md) —— 想做装配、插拔、双臂协同等精细接触（起点：阻抗控制，1985）
- [如果目标是导航（SLAM → Nav2 → VLN → 导航 VLA）](depth-navigation.md) —— 想让机器人知道自己在哪、该往哪走（起点：概率 SLAM，1986）
- [如果目标是模型架构](depth-model-architecture.md) —— 从[表征、动作头或部署预算](depth-model-architecture.md#lab-d12)切入，按瓶颈反推网络选型（起点：反向传播，1986）
- [如果目标是双/多机器人协作](depth-multi-robot-collaboration.md) —— 车队调度先做[双机会车](depth-multi-robot-collaboration.md#lab-d13)，共同搬运另学物理耦合与闭链控制（起点：多机器人协同操作力学与闭链控制，ICRA 1987）
- [如果目标是模仿学习与技能迁移](depth-imitation-learning.md) —— 想从人类演示数据学习技能（起点：行为克隆，1988）
- [如果目标是 RL 运动控制](depth-rl-locomotion.md) —— 想用强化学习驱动人形 locomotion（起点：Q-learning，1989）
- [如果目标是 Loco-Manipulation（移动操作）](depth-loco-manipulation.md) —— 想让机器人边走边动手（起点：移动操作臂协调控制，1994）
- [如果目标是人形足球（全向行走 → 感知踢球 → 多机战术）](depth-humanoid-soccer.md) —— 想让机器人追球、射门、打整场比赛（起点：首届 RoboCup，1997）
- [如果目标是动作重定向（人体动作 → 机器人参考轨迹）](depth-motion-retargeting.md) —— 想把人体/动物动捕、视频动作变成人形或四足可执行参考（起点：Gleicher 动作重定向，1998）
- [如果目标是 AI 竞速赛车](depth-car-racing.md) —— 单车控制后可直接做[系统辨识与安全验证](depth-car-racing.md#lab-d19)。极限漂移、多车博弈按任务选读（起点：DARPA 无人车沙漠竞速挑战赛，2004）
- [如果目标是人形群控展演（群舞同步 → 编队走位 → 群体特技仿真）](depth-humanoid-swarm-performance.md) —— 在多机仿真中验证失步保护和重新入列，低速实机排练选做（起点：央视春晚 540 台 Alpha 1S 群舞，2016）
- [如果目标是 AI 竞速无人机（动力学与感知 → 轨迹跟踪或竞速 RL → 飞控接管验证）](depth-drone-racing.md) —— 在仿真中飞越连续门框，验证断流接管。通过拆桨台架标定与接管复测后可选做受控首飞（起点：首届 IROS 自主无人机竞速赛，2016）
- [如果目标是跨本体迁移](depth-cross-embodiment.md) —— 换机型先统一接口，再做[直接适配](depth-cross-embodiment.md#lab-d22)。使用人体轨迹时加做重定向（起点：Devin 等模块化多机器人策略迁移，ICRA 2017）
- [如果目标是 Sim2Real（域差分析 → 资产与执行器对齐 → 分级验证）](depth-sim2real.md) —— 验证控制器或策略的仿真域差和部署条件，按需重训，实测选做（起点：域随机化 DR，2017）
- [如果目标是人形拳击（自主策略或遥操作 → 共同安全验收）](depth-humanoid-boxing.md) —— 在仿真中验证限幅、保护接管与停机（起点：MuJoCo 人形对抗自博弈，2017）
- [如果目标是 ICL（具身上下文学习）](depth-icl.md) —— 想让机器人读完一条示范就会做新任务、且不动权重（起点：One-Shot Imitation Learning，NeurIPS 2017）
- [如果目标是 BFM（人形行为基础模型）](depth-bfm.md) —— 想用一个 checkpoint 控住人形全身（起点：DeepMimic 动作跟踪谱系，2018）
- [如果目标是具身模型测评（认知 → 世界模型 → 策略成功率 → 运控指标 → sim↔real 校准）](depth-embodied-eval.md) —— 想证明/证伪一个具身模型（含 locomotion / 全身跟踪等运控模型）到底好不好（起点：RLBench 标准化视觉操作评测套件，2019）
- [如果目标是感知越障（盲走基线 → 感知策略 → 失效回退）](depth-perceptive-locomotion.md) —— 学会跨越障碍，感知失效时在不可盲走的地形上停稳并重规划（起点：2020s 感知策略浪潮）
- [如果目标是智能体机器人](depth-agentic-robotics.md) —— 选定执行方式，核验物理结果与安全恢复。固定技能可[直接评测](depth-agentic-robotics.md#lab-d29)，需要更新策略时再学后训练（起点：SayCan 与 Code as Policies，2022）
- [如果目标是动作生成（文本/多模态 → 人形动作）](depth-motion-generation.md) —— 想用生成模型造出人体/人形动作（起点：MDM 扩散动作生成，2022）
- [扩散与流匹配策略（Diffusion & Flow Matching）](depth-robotics-diffusion-dit-flow.md) —— 想按动作去噪机制演进读 DP / DiT-Block / RDT / π₀ / GR00T / Dita / PredActor（起点：Diffusion Policy，2023）
- [如果目标是 VLA（视觉-语言-动作模型）](depth-vla.md) —— 想让机器人听懂指令干活（起点：RT-2 确立 VLA，2023）
- [如果目标是 Real2Sim（可仿真判据 → 几何外观重建 → 物性关节化 → 场景/episode 孪生 → 回训评测）](depth-real2sim.md) —— 想把真实世界压成可训练/可评测的仿真资产（起点：3D Gaussian Splatting 规模化重建，2023）
- [如果目标是具身数据（金字塔分层 → 采集 → 清洗标注 → 格式聚合 → 扩增合成 → 配比飞轮）](depth-embodied-data.md) —— 想为具身模型建一条可交付的数据供给管线（起点：Open X-Embodiment 跨具身数据聚合，2023）
- [如果目标是 WAM（世界–动作模型）](depth-wam.md) —— 想让策略在出动作前显式预知世界会怎么变（起点：World Action Models 综述形式化，2026）

说明：主路线的 **L−1 全景层**、**L7 出口层** 与 **L8–L12 Physical AI 扩展层** 提供全栈鸟瞰；导航、感知越障、硬件等方向按上面的目标进入已有纵深路线。

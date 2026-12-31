# 遥操作（Teleoperation）

**首屏导读**：

- **为谁**：想搭一套实时操控人形机器人、并顺带采集示范数据的人。
- **路径**：Stage 0–5 · 全景与定位 → 输入接口与硬件 → 映射与延迟 → 分支选读（全身 / 手指与灵巧手）→ 下游闭环与进阶。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支；上接[动作重定向纵深](depth-motion-retargeting.md)，下供[模仿学习](depth-imitation-learning.md)与 [BFM](depth-bfm.md) 纵深的训练数据。

## 按目标选读

<a id="study-guide"></a>

- **起步**　具备 M02 关节映射和 M04 限幅记录时，先读[遥操作任务](../wiki/tasks/teleoperation.md)，把手柄增量映射到工具系，区分采样时刻与执行时刻。
- **任务选读**　先用 T3 仿真做[追踪丢失与接管](#lab-d02)。重新授权前只要有一帧原操作者的指令生效，就判失败。全身跟随接 Stage 3，手指接触接 Stage 4。
- **研究复现**　沿 [XRoboToolkit](../wiki/entities/paper-xrobotoolkit.md) 的输入链路，从直接跟随改到短时预测。同一段轨迹、同一组延迟和乱序下，跟随误差变小会不会增大发出停止指令后的末端位移？
- **带回主线**　给 [M06](motion-control.md#module-m06) 交按控制来源切分的示范、接管区间和不可用标签清单。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>全景与定位<br/><em>问题定义 / 输出形态</em>"]
  S1["<b>Stage 1</b><br/>输入接口与硬件<br/><em>XR / leader / 外骨骼 / 手套 / 视觉</em>"]
  S2["<b>Stage 2</b><br/>映射与延迟<br/><em>笛卡尔 IK / 重定向 / 双边稳定</em>"]
  S3["<b>Stage 3</b><br/>人形全身遥操作<br/><em>三点补全 → 全身跟踪 → WBC/流形</em>"]
  S4["<b>Stage 4</b><br/>手指/灵巧手遥操作<br/><em>手姿估计 → 手部重定向 → 触觉</em>"]
  S5["<b>Stage 5</b><br/>下游闭环与进阶<br/><em>IL / 无机器人采集 / 极端场景</em>"]

  S0 --> S1 --> S2
  S2 --> S3 --> S5
  S2 --> S4 --> S5

  classDef stage fill:#0f2f30,stroke:#00cec9,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是想搭"人操控 → 机器人执行 + 数据采集"闭环的人——人形数据飞轮的第一桶数据几乎都要穿过遥操作这道闸
- 遥操作解决 **人机异构映射 + 实时闭环** 两件事：人和机器人 DOF、工作空间、动力学都不同（Stage 2），又要在几十毫秒延迟内闭环（Stage 2 双边稳定），还要同时管**全身**（Stage 3）与**手指**（Stage 4）两条 DOF 差异极大的子链
- 本路线把用户最关心的两块——**人形机器人全身遥操作**与**手指遥操作**——分别单列为 Stage 3 与 Stage 4，各自有独立的映射难点、低层控制与硬件谱系
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 本路线横跨主路线 [L1（运动学）](motion-control.md#l1-机器人学骨架)（臂部 IK 是 Stage 2/3 的直接前置）与 L5（RL 与模仿学习：全身跟踪策略与下游 IL）
- [动作重定向纵深](depth-motion-retargeting.md) 把"离线把人体动作变参考轨迹"展开成完整谱系；本路线关心的是**实时、在环、带延迟预算**的那一版重定向，并额外覆盖硬件接口与手指子链
- 如果目标偏"边走边动手"的任务面，走 [Loco-Manipulation 纵深](depth-loco-manipulation.md)；本路线聚焦"人怎么把动作灌进机器人"这一侧

---

## Stage 0 遥操作全景与定位

**先分清遥操作的三种输出形态（示范数据 / 部署期接管 / 竞技操控），再选接口，否则会按错误的目标选错误的系统。**

### 前置知识
- Python 熟练，能读懂旋转表示（四元数 / 旋转矩阵 / 6D）
- 对人形机器人 DOF 结构有基本概念（浮动基 + 双臂 + 双手 + 双腿）

### 核心问题
- 遥操作到底在解什么：人机异构下的**实时**动作映射，同时把操作过程沉淀为可学习的示范
- 三种输出形态的评价线为什么不同：**示范数据采集**（要覆盖度与一致性）、**部署期干预接管**（要接得住、不把犹豫学进策略）、**竞技/极端操控**（要低延迟与鲁棒）
- 遥操作在数据管线里的位置：采集 → 清洗 → 重定向 → 模仿学习训练 → 部署
- 遥操作与动捕、外骨骼、无机器人采集的边界在哪

### 推荐做什么
- 读遥操作主入口页，把"为什么重要 / 关键挑战 / 主流系统 / 下游 pipeline"过一遍
- 读一篇综述，建立"接口 × 机器人 × 数据规模"的三维选型直觉

### 推荐读什么
- [Teleoperation（遥操作）](../wiki/tasks/teleoperation.md) — 主入口：挑战 / 系统对比表 / 到策略学习的 pipeline
- [Teleoperation of Humanoid Robots: A Survey（论文笔记）](../wiki/entities/paper-notebook-teleoperation-of-humanoid-robots-a-survey.md) — 综述级全景
- [操作演示数据采集指南（Query）](../wiki/queries/demo-data-collection-guide.md) — 采集侧实操
- [ROVE](../wiki/entities/paper-rove-humanoid-vla-intervention.md) — 为什么"部署期接管 ≠ 专家示范"

### 学完输出什么
- 能一句话说清遥操作解决什么、三种输出形态各要什么
- 能画出"遥操作采集 → 训练 → 部署"数据管线并标出误差来源

---

## Stage 1 输入接口与硬件通道

**遥操作的上限先由接口决定：XR、leader、外骨骼、数据手套、纯视觉各自能采到什么、丢什么，是后续一切的前提。**

### 前置知识
- Stage 0 内容
- 基本的传感与通信概念（USB HID / evdev、OpenXR、DDS）

### 核心问题
- 五类接口谱系的取舍：**XR 头显 + 手柄**（AVP / PICO / Quest）、**leader–follower 主从臂**（ALOHA / GELLO）、**上肢外骨骼**（等动学 cockpit）、**数据手套 / 光学动捕**、**纯视觉**（无穿戴）
- 各接口的采集完备度：末端位姿够不够、有没有手指关节、有没有力/触觉、有没有下身
- 跨平台 XR 中间层怎么把设备差异收拢成统一追踪流
- 无机器人（UMI 式手持）采集为什么能把"采集"与"具体机器人"解耦

### 推荐做什么
- 用一套开源 XR 遥操作栈（跨平台中间层）把头 + 双手追踪流接到一个人形模型上，观察延迟与追踪抖动
- 把同一个抓取任务分别用 leader 臂与 VR 手柄采一遍，对比末端精度与操作员疲劳

### 推荐读什么

- [Unified Teleop XR](../wiki/entities/unified-teleop-xr.md) — 读头显和手柄姿态，再校验设备能力、坐标与发布有效性。

- [SO-ARM102 开源领从机械臂](../wiki/entities/so-arm102-robonine.md) — LeRobot、平行夹爪及硬件配电的低成本示教硬件实例。
- [数据手套 vs 视觉遥操作（对比）](../wiki/comparisons/data-gloves-vs-vision-teleop.md) — 采集通道选型主入口
- [Figure 穿戴式示教数据采集申请](../wiki/entities/patent-figure-portable-data-collection-us20260364774a1.md) — 机械关节链与腕/躯干传感器测上肢，再映射为遥操作目标；20 ms 是发指令前的权利要求条件，不是闭环实测。
- [诺亦腾机器人 · Adam-U](../wiki/entities/noitom-robotics.md) — 查看动捕输入如何经 ROS 2 重定向到机器人关节状态，并区分头显双目回传与录制数据。
- [XRoboToolkit](../wiki/entities/paper-xrobotoolkit.md) — OpenXR 跨平台 XR 遥操作中间层（PICO/Quest）
- [ACE 跨平台视觉外骨骼系统（论文笔记）](../wiki/entities/paper-notebook-ace-a-cross-platform-visual-exoskeletons-system.md) 与 [NuExo 上肢外骨骼（论文笔记）](../wiki/entities/paper-notebook-nuexo-a-wearable-exoskeleton-covering-all-upper.md) — 外骨骼 cockpit
- [UME-EXO](../wiki/entities/paper-ume-exo.md) — 外骨骼实时力矩反馈 + 全身臂形采集
- [HandUMI](../wiki/entities/handumi.md) 与 [mimic wearable U1](../wiki/entities/mimic-wearable-u1.md) — 无机器人手持/外骨骼采集
- [HiFi-UMI](../wiki/entities/paper-hifi-umi.md) — 高保真无机器人双臂 UMI（~3 mm 精度、<40 µs 同步、六视角），zero-robot 后训练匹配同域遥操作；开源 HiFi-UMI-2K（2000 h，CC BY 4.0），采数系统代码截至入库日未发布
- [RIO（Robot I/O）](../wiki/entities/robot-io-rio.md) — 多设备遥操作的 Node 化抽象
- [xpad](../wiki/entities/xpad.md) 与 [Oculus Quest Teleop](../wiki/entities/oculust-quest-teleop.md)、[Isaac Teleop](../wiki/entities/isaac-teleop.md) — 手柄内核驱动 / VR / 仿真内录制
- [Panthera-HT 开源六轴力矩控制臂](../wiki/entities/cn-os-panthera-ht-main.md) — Stage 1 桌面级主从臂与 LeRobot 采集硬件案例，区分关节力矩控制和双向力反馈
- [ALOHA](../wiki/entities/aloha.md) — 低成本 leader–follower 双臂
- [ALOHA 2](../wiki/entities/aloha-2.md) — Google DeepMind 硬件迭代：夹爪/机架/重力补偿升级 + D405 四相机阵列，开源 Menagerie 仿真工位（系统辨识后）与初代绑定同一套资产

### 学完输出什么
- 一份自己方向的接口选型表（末端 / 手指 / 力触觉 / 下身 / 成本五列）
- 一条能把 XR 或 leader 追踪流实时接到机器人模型的最小采集回路

---

## Stage 2 映射与延迟：从设备信号到机器人指令

**遥操作是"带延迟预算的实时重定向"：末端跟踪、构型连续、延迟补偿、双边稳定四件事要一起解。**

### 前置知识
- Stage 1 内容
- 正/逆运动学（FK/IK）概念（参考主路线 [L1](motion-control.md#l1-机器人学骨架) 与 [动作重定向纵深](depth-motion-retargeting.md) Stage 1）
- 线性代数与最小二乘

### 核心问题
- 臂部笛卡尔跟踪：VR/手柄每 tick 给末端 `T_target`，怎么求"离当前关节角最近的单解 IK"以保持构型连续
- 实时重定向 vs 离线重定向的差异：延迟预算、滑窗推理、安全限幅
- 双边遥操作稳定性：力反馈闭环下如何在通信延迟中保持无源/稳定
- 几何/闭式重定向为什么在上身遥操作里够用又便宜

<a id="lab-d02"></a>

### 丢失追踪后，谁能重新发指令？

先在仿真里完成这项练习，再选全身或手指分支。准备 [M02 关节映射](motion-control.md#module-m02)与 [M04 限幅记录](motion-control.md#module-m04)。让输入设备和控制器使用可比的时钟，给每帧记录采样时刻、序号、来源和授权轮次。超时按采样时刻判定，迟到的旧帧不能续期。

1. 复跑[实时系统的接管实验](depth-realtime-systems.md#lab-n3)。在 `runs/roadmap/n3/events.csv` 选 `scenario=teleop`，按 `t_ms` 排列。逐行核对 `source`、`owner` 和 `decision`。接管后分别送一帧旧包和一帧来自原操作端的新包。即使新包未过期，重新授权前也必须拒绝。
2. 在自己的仿真里重放同一段末端运动，依次注入追踪丢失、乱序和恢复。丢失时撤销跟随，转入已验证的保持或受控停止。恢复后清队列，重设相对位姿并核对限幅，人工确认新一轮授权后才能重新跟随。
3. **T3 交付**　报告过期帧与越权帧的执行次数，两项都须为零。记录恢复首帧相对上一条已执行指令的末端位移、旋转角和峰值速度，逐项对照预设限制。时序日志只验证权限，位姿跳变另用运动回放测量。

**示范交给 [M06](motion-control.md#module-m06)。** 保留源轨迹编号，标出从接管到重新授权的半开区间、接管原因和实际控制源。跨边界的动作块拆开或掩码，禁止把接管段误作操作者示范。再按[源轨迹分组](depth-embodied-data.md#lab-d34)。研究时给两组相同的丢帧序列，比较重设相对位姿与限速追赶原目标的恢复时间及峰值速度。

### 推荐做什么
- 用解析 IK（如 ssik）对一个 6R/7R 臂做 VR 末端跟踪，验证 `q_seed` 最近分支与跳变检测触发重规划
- 给回路人为注入 100–200 ms 延迟，观察精细对齐任务的成功率退化，试一版预测性显示

### 推荐读什么

- [Spectacles × DimOS：OpenYAM AR 遥操作](../wiki/entities/spectacles-dimensional-os.md) — Stage 2 实例：台架坐标注册、共享末端目标、连续 IK 跟随与轨迹预览/授权分离。
- [AgiBot 真机数据质量隐藏变量（arXiv:2611.22388）](../wiki/entities/paper-hidden-variables-real-robot-data-quality-2611-22388.md) — 以 25 款本体与两项遥操作对照量化姿态工作空间、控制并行、接触柔顺、端到端时延如何影响示教效率和后续策略行为。
- [ssik（解析逆运动学）](../wiki/entities/ssik.md) — 6R/7R 臂 `q_seed` 最近分支与 `seed_tolerance` 跳变检测
- [Motion Retargeting](../wiki/concepts/motion-retargeting.md) 与 [Motion Retargeting Pipeline](../wiki/concepts/motion-retargeting-pipeline.md) — 重定向问题与管线
- [GMR（运动学重定向）](../wiki/methods/motion-retargeting-gmr.md) — 先几何对齐、物理留给下游
- [Whole-Body Bilateral Teleoperation（论文笔记）](../wiki/entities/paper-notebook-whole-body-bilateral-teleoperation-with-multi-st.md) — 多站点双边遥操作稳定
- [运动学可行与动力学可行](../wiki/concepts/kinematic-vs-dynamic-feasibility.md) — "摆得出姿势" ≠ "站得住、跟得上"

### 学完输出什么
- 一个能跑的 VR → 臂末端解析 IK 实时跟踪脚本，带构型连续与跳变保护
- 能说清"延迟从哪来、在哪补、双边稳定靠什么保证"

---

## Stage 3 人形全身遥操作

**全身遥操作难在"稀疏输入 + 全身 DOF + 站得住"：头手三点要补全下身，参考要经得起全身跟踪策略与低层 WBC 的执行。**

### 前置知识
- Stage 2 内容
- 可接入现成的全身跟踪器。自行训练时先学 [RL 纵深](depth-rl-locomotion.md) 的策略训练，再按 [M07](motion-control.md#module-m07) 做单段跟踪与留出复测。
- [Whole-Body Control](../wiki/concepts/whole-body-control.md) 基本概念

### 核心问题
- 稀疏遥操作输入（头 + 双手三点，或加腰/踝 tracker）如何补全成全身参考：运动学规划补下身 vs 学习式补全
- 全身跟踪策略（GMT）怎么把噪声人体参考变成真机可执行的全身动作：TWIST2 / SONIC 谱系
- 低层稳定的两条路：显式 WBC vs 行为基础模型的运动流形约束（BFM-Zero）
- 重载、非结构化地形、闭环全局位姿各自给全身遥操作加了什么约束
- 门控专家 / 运动先验为什么比"蒸馏成一个统一策略"更能保住高动态技能

### 推荐做什么
- 跑通一条"VR 三点 → SMPL/关键点重定向 → 全身跟踪策略"的仿真遥操作回路，观察下身补全质量与跌倒率
- 对同一段全身遥操作分别用"逐帧硬跟踪"与"运动流形约束"低层，对比稳定性与可行域

### 推荐读什么
- [Humaniom-WBC + Sim2real Workbench](../wiki/entities/humaniom-wbc.md) — 四种控制模式共用参考输出，录制后以时间戳对齐相机、实测状态和参考，支持人工纠错与 LeRobot 导出。
- [Whole-Body Tracking Pipeline](../wiki/concepts/whole-body-tracking-pipeline.md) 与 [WBT 纵深汇总](../wiki/overview/hub-wbt.md) — 全身跟踪主链路
- [SONIC（规模化运动跟踪）](../wiki/entities/nvidia-sonic.md) 与 [TWIST2](../wiki/entities/paper-twist2.md) — 双 GMT 后端，头手三点驱动上身 + 规划补下身
- [MoViC：单目视频流实时全身控制](../wiki/entities/paper-movic-monocular-video-whole-body-control.md) — 单 RGB 相机经 SAM 3D Body/GMR、FLD 10→50 Hz 外推驱动 PM01；θ 频域条件化 BFM 的仿真消融与真机遥操作对照，官方代码待发布
- [BFM-Zero](../wiki/entities/paper-bfm-zero.md) 与 [BFM 纵深](depth-bfm.md) — 运动流形约束的低层，VR 遥操作是其接口之一
- [HEFT](../wiki/entities/paper-heft.md) — 嘈杂 raw VR + WPC 双手负载，全尺寸 L7 重载遥操作
- [PILOT](../wiki/entities/paper-pilot-perceptive-loco-manipulation.md) — VR 长程 loco-manip + 感知 MoE 全身 LLC
- [CLOT](../wiki/entities/paper-amp-survey-16-clot.md) — 闭环全局位姿的长时程无漂移全身遥操作
- [TeleGate](../wiki/entities/paper-telegate.md) — 门控选冻结专家 + VAE 运动先验，高动态跑跳/跌倒恢复
- [CWI](../wiki/entities/paper-cwi-composite-humanoid-whole-body-imitation.md) — Quest 双手 9D keypoint + 速度/身高蒸馏接口，无需全身 MoCap
- [Teleopit](../wiki/entities/paper-teleopit.md) — PICO VR 单一传感源统一驱动全身跟踪 + 跨形态灵巧手优化重定向 + 主动视觉，History Encoder + failure-aware rewind；持出集 Mocap SR 91.7% / PICO SR 100.0%，均超 TWIST2/SONIC/HoloMotion；96 条演示训 ACT 90% / GR00T 95%，五仓开源
- [CHILD 全身人形遥操作系统（论文笔记）](../wiki/entities/paper-notebook-child-a-whole-body-humanoid-teleoperation-system.md) 与 [HOMIE 等动学外骨骼 cockpit（论文笔记）](../wiki/entities/paper-loco-manip-161-040-homie.md)

### 学完输出什么
- 一条从 VR 稀疏输入到全身可执行动作的端到端遥操作回路
- 能说清"稀疏输入怎么补全、低层用 WBC 还是流形、高动态怎么不塌"的取舍

---

## Stage 4 手指与灵巧手遥操作

<a id="finger-slip"></a>

**复盘一次自动增力。** 打开 [N5 指腹滑移实验](depth-contact-manipulation.md#lab-n5)的 `feedback.csv`，取 `pull / fusion`，标出第 5 拍滑移和第 7 拍自动增力。给力通道单独标注控制来源，从增力到回合结束标为自动干预。脚本只模拟控制器，操作员命令记为缺失。采集真实示范时另存操作员请求、实际执行和归还控制权时刻，沿用[接管标注](#lab-d02)。

**手指遥操作是全身遥操作里 DOF 密度最高、观测最难、接触最敏感的子链：人手 ~21 DOF 要映射到 6–20+ DOF 机械手，还要保住接触语义。**

### 前置知识
- Stage 2 内容（手部映射同样是带约束的实时 IK）
- [动作重定向纵深](depth-motion-retargeting.md) Stage 6 方向 B（灵巧手接触保持重定向）

### 核心问题
- 手部姿态怎么来：**数据手套/触觉手套**（关节角直接量）vs **纯视觉手姿估计**（AVP/相机，省穿戴但丢遮挡与力）
- 手部重定向的核心矛盾：**关节空间直接映射**（同构手）vs **指尖/接触任务空间映射**（异构手），以及统一手部动作空间怎么抽象
- 接触保持：从全身骨架级映射细化到**手-物接触拓扑保持**，避免穿模/脱触
- 触觉回灌：机器人端触觉（GelSight/F-T）进策略，操作员端力触觉显示尺寸/刚度
- 双手协调与灵巧手硬件谱系对可达重定向的约束

### 推荐做什么
- 用一副（或视觉估计的）手姿把人手关节角映射到一只开源灵巧手，先做关节空间直接映射，再做指尖任务空间 IK，对比抓取成功率与穿模
- 给手部重定向加一个接触保持项（指尖-物面距离约束），统计脱触帧比例下降

### 推荐读什么
- [数据手套 vs 视觉遥操作（对比）](../wiki/comparisons/data-gloves-vs-vision-teleop.md) — 手部采集两条通道的主对比
- [Dexterous Kinematics（灵巧手运动学）](../wiki/concepts/dexterous-kinematics.md) 与 [UHAS 统一手部动作空间](../wiki/methods/uhas-unified-hand-action-space.md) — 手部映射抽象
- [TopoRetarget](../wiki/methods/toporetarget-interaction-preserving-dexterous-retargeting.md)、[SPIDER](../wiki/methods/spider-physics-informed-dexterous-retargeting.md) 与 [DynaRetarget vs TopoRetarget（对比）](../wiki/comparisons/dynaretarget-vs-toporetarget-retargeting.md) — 接触保持灵巧手重定向
- [Bunny-VisionPro 实时双手灵巧遥操作（论文笔记）](../wiki/entities/paper-notebook-bunny-visionpro-real-time-bimanual-dexterous-tel.md)、[DexUMI（论文笔记）](../wiki/entities/paper-notebook-dexumi-using-human-hand-as-the-universal-manipul.md)、[DexterCap（论文笔记）](../wiki/entities/paper-notebook-dextercap.md) — 视觉/手持手指采集
- [ManuPrax ARC-0 Preview](../wiki/entities/manuprax-arc0.md) — TeleDexter 后续的 S2→S0 分层接口与同类别新物体泛化（演示/采访级证据，尚无开放训练代码）。
- [TeleDexter](../wiki/entities/paper-teledexter.md) — **hand–object co-tracking** 低层控制器：MoCap 指尖+物体目标 → 仿真 RL 零样本真机；七任务平均 **75.2% SR**，并作灵巧采数引擎（**未开源**）
- [NestDex](../wiki/entities/paper-nestdex.md) — **copilot 嵌套采数**：人控臂 + 1-DoF clutch，内层本体感觉手技能生成手指；部署时外层 visuomotor **卸掉内层**（arXiv:2608.13362，**未开源**）
- [GLIDE](../wiki/entities/paper-glide-beyond-human-demonstration.md) — 从任务描述和遥操作代码推断失败模式，把规则护栏插入采集与部署过程，帮助完成难以直接示范的动作。
- [OSMO 开源触觉手套（论文笔记）](../wiki/entities/paper-notebook-osmo-open-source-tactile-glove-for-human-to-robo.md) 与 [ByteDexter 20-DOF 灵巧手遥操作（论文笔记）](../wiki/entities/paper-notebook-dexterous-teleoperation-of-20-dof-bytedexter-han.md) — 触觉手套 / 高 DOF 手
- [HapMorph](../wiki/entities/paper-hapmorph-pneumatic-haptic-render.md) 与 [Touch Dreaming 触觉策略](../wiki/methods/humanoid-transformer-touch-dreaming.md) — 操作员侧力触觉显示 / 机器人侧触觉进策略
- [Touch2Robot](../wiki/entities/paper-touch2robot.md) — 把手套触觉、人体动作和物体跟踪用于实时重定向，让示范者在采集时看到目标机器人的接触反馈。
- 灵巧手硬件谱系：[Shadow Hand](../wiki/entities/shadow-hand.md)、[Allegro Hand](../wiki/entities/allegro-hand.md)、[RUKA v2](../wiki/entities/ruka-v2-hand.md)、[ORCA Hand](../wiki/entities/orca-hand.md)、[mimic hand M1](../wiki/entities/mimic-hand-m1.md)、[MIDAS Hand](../wiki/entities/midas-hand.md)、[Handroid](../wiki/entities/handroid.md)
- [CoordEx 灵巧人形 loco-manipulation](../wiki/entities/paper-coordex-dexterous-humanoid-loco-manipulation.md) — 全身 + 灵巧手协同遥操作
- [Dex-DAgger：主动柔顺手套纠正灵巧手策略](../wiki/entities/paper-dex-dagger.md) — 通过主动手套在策略运行时局部修正单指并借助接触反馈平滑交还控制权
- [Fiber Optic Sensing Glove](../wiki/entities/paper-fiber-optic-sensing-glove.md)（Meta / Shirley Ryan）— 五指多芯 FBG 形状传感光纤 + 手背路由枢纽配准 + Momentum IK，抗遮挡零漂移，一次性校准后操纵阶段 F.MKPE 4.9 mm（未公开代码）

### 学完输出什么
- 一条从人手姿态（手套或视觉）到灵巧手可执行指令的实时手部重定向回路
- 能说清"手姿从哪来、异构手怎么映射、接触怎么不丢、触觉要不要回灌"的取舍

---

## Stage 5 下游闭环与进阶方向

**遥操作不是终点：产物要经得起模仿学习训练、大规模采集与真机部署的检验。**

### 前置知识
- Stage 3 或 Stage 4 内容，按全身/手部采集任务选择；双链集成时再合读

### 核心问题
- 遥操作示范进入模仿学习的完整链路：`(obs, action)` 序列 → BC / ACT / Diffusion Policy → 部署
- 无机器人采集怎么把"采集"规模化：UMI 式手持 + 后期重定向到多种机器人
- 部署期干预接管的正确用法：为什么要价值引导提取而非一律当专家 BC
- 数据规模与 benchmark：家庭级大规模遥操作集、遥操作模拟 benchmark
- 极端场景：重载、竞技全接触、手术等对遥操作系统的额外要求

### 推荐做什么
- 先回查 [Stage 2 接管标注](#lab-d02)，再把 Stage 3 或 4 的有效示范交给 BC、ACT 或扩散策略，报告成功率与数据效率
- 对"有/无失败示范过滤"两组数据各训一版策略，验证数据质量对收敛的影响

### 推荐读什么

- [RoboOH 2.0](../wiki/entities/robooh.md) — Stage 5 系统集成案例：从遥操作录制、LeRobot 数据转换到板端策略推理，分别核对软件契约与板卡验证。
- [Hebbian RUA：语言到机器人工具执行](../wiki/entities/hebbian-rua.md) — 将观测、模型工具调用、运行时与电机控制分层。
- [Imitation Learning](../wiki/methods/imitation-learning.md) 与 [Diffusion Policy](../wiki/methods/diffusion-policy.md) — 遥操作数据的主要消费者
- [BifrostUMI](../wiki/entities/paper-bifrost-umi.md) 与 [HALOMI](../wiki/entities/paper-halomi-humanoid-loco-manipulation.md) — 无机器人示范 → 人形全身 visuomotor
- [HALO：人机对齐的全身移动操作示教](../wiki/entities/paper-halo-2611-16439.md) — Stage 5 采集到部署案例：末端牵引 + 被动差速平台、去手与底盘延迟对齐、π₀.₅/RTC 训练；与无机器人采集区分
- [ROVE](../wiki/entities/paper-rove-humanoid-vla-intervention.md) — 部署期 MoCap 接管与次优接管轨迹的 RL 后训练
- [AutoIntervene](../wiki/entities/paper-autointervene.md) — action-chunking 策略的校准双向接管（部署期）
- [NestDex](../wiki/entities/paper-nestdex.md) — 采数期 copilot；外层 BC 部署不再依赖内层手技能（arXiv:2608.13362）
- [HIW-500 数据集](../wiki/entities/hiw-500-dataset.md) — 500+ h / 23K+ 集家庭级全身遥操作开源集
- [TeleopBench（论文笔记）](../wiki/entities/paper-notebook-teleopbench-a-simulator-centric-benchmark-for-du.md) 与 [HumanoidArena](../wiki/entities/paper-humanoidarena.md) — 遥操作 / 分层控制评测后端
- [EgoDex（论文笔记）](../wiki/entities/paper-notebook-egodex-learning-dexterous-manipulation-from-larg.md) — 大规模 egocentric 灵巧数据

**进阶方向：**
- **无遥操作合成 vs 遥操作采集成本**——参考 [动作生成纵深](depth-motion-generation.md) 与 [Real2Sim/合成演示](depth-real2sim.md) 一侧的对照
- **极端与商用场景**：[HEFT](../wiki/entities/paper-heft.md) 重载、[REK](../wiki/entities/rek.md) / [URKL](../wiki/entities/urkl.md) 竞技格斗、[Humanoid Surgeon](../wiki/entities/paper-humanoid-surgeon-in-vivo-laparoscopy.md) 手术 in vivo
- **跨具身遥操作**：一套人体参考驱动异构人形/机械手，参考 [动作重定向纵深](depth-motion-retargeting.md) Stage 6
- **实时接管在线学习**：[Live Imitation](../wiki/entities/paper-live-imitation.md) — 将人工遥操接管、扩散策略训练与真机推理并行，在任务未结束时即可热发布新权重

### 学完输出什么
- 一条从遥操作采集走到可部署策略的端到端管线
- 对"遥操作质量 ↔ 下游策略效果"的因果链有实验级认识

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 问题定义与输出形态 | [Teleoperation](../wiki/tasks/teleoperation.md) |
| Stage 1 | 输入接口与硬件 | [数据手套 vs 视觉遥操作](../wiki/comparisons/data-gloves-vs-vision-teleop.md) |
| Stage 2 | 映射与延迟/双边稳定 | [ssik（解析 IK）](../wiki/entities/ssik.md) |
| Stage 3 | 人形全身遥操作 | [Whole-Body Tracking Pipeline](../wiki/concepts/whole-body-tracking-pipeline.md) |
| Stage 4 | 手指/灵巧手遥操作 | [Dexterous Kinematics](../wiki/concepts/dexterous-kinematics.md) |
| Stage 5 | 下游闭环与进阶 | [Imitation Learning](../wiki/methods/imitation-learning.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [模仿学习与技能迁移](depth-imitation-learning.md) — 遥操作示范的主要下游
  - [动作重定向](depth-motion-retargeting.md) — Stage 2/4 用其工具箱；差别在实时、在环、带延迟
  - [具身数据](depth-embodied-data.md) — 示范如何清洗、标注、入库与配比
  - [接触操作](depth-contact-manipulation.md) — 手指遥操作接触保持的邻接路线

## 参考来源

- [Teleoperation（遥操作）](../wiki/tasks/teleoperation.md) 与 [数据手套 vs 视觉遥操作](../wiki/comparisons/data-gloves-vs-vision-teleop.md) — 主入口与接口选型
- Goertz, *Master-Slave Manipulator*（Argonne National Laboratory, 1954）— 主从机械手遥操作的奠基工作，遥操作/远程机器人学的起点
- He et al., *OmniH2O: Universal and Dexterous Human-to-Humanoid Whole-Body Teleoperation* (2024) — 人形全身遥操作代表作
- "XRoboToolkit"（arXiv:2508.00097，SII 2026 Best Paper）— OpenXR 跨平台 XR 遥操作套件
- [TWIST2](../wiki/entities/paper-twist2.md)、[HEFT](../wiki/entities/paper-heft.md)、[TeleGate](../wiki/entities/paper-telegate.md)、[CWI](../wiki/entities/paper-cwi-composite-humanoid-whole-body-imitation.md) — 全身遥操作低层与接口谱系
- [TopoRetarget](../wiki/methods/toporetarget-interaction-preserving-dexterous-retargeting.md)、[UHAS](../wiki/methods/uhas-unified-hand-action-space.md) — 手指遥操作重定向与手部动作空间

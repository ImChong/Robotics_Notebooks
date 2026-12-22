# 人形群控展演（Humanoid Swarm Performance）

**首屏导读**：

- **为谁**：想让一群人形机器人同台整齐跳舞、变换队形、协同炫技的人。
- **路径**：Stage 0–5 · 展演谱系与两大范式 → 单机动作基座 → 群舞同步 → 编队走位 → 群体特技仿真 → 进阶方向。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支；简写 HSP（Humanoid Swarm Performance）。

## 按目标选读

<a id="study-guide"></a>

- **起步**　能在仿真里单机跟踪一段动作后，读[多机器人协调](../wiki/concepts/humanoid-multi-robot-coordination.md)。让两机按同一时间轴回放，区分时钟偏移和实际动作滞后。
- **任务选读**　按 Stage 2–3 检查同步与队形，再做[四机失步仿真](#lab-d20)（T3）。一机落后时检查相邻机扫过的空间。间距越界或过早入列均判失败。
- **研究复现**　从单机动作跟踪到[长时舞台表演](../wiki/entities/paper-festival-video-stage-dance.md)。固定编舞、初态和丢包序列，局部重同步比整队暂停快多少，最小间距是否仍达标？
- **带回主线**　把节拍偏差、最近距离和恢复时刻交给 [M08](motion-control.md#module-m08)。低速排练的实测范围单列。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>全景与前置<br/><em>展演任务谱系 · 预编排 vs 在线协调</em>"]
  S1["<b>Stage 1</b><br/>单机动作基座<br/><em>重定向 / 跟踪 RL / 音乐驱动生成</em>"]
  S2["<b>Stage 2</b><br/>群舞同步<br/><em>时间轴编排 · 时钟同步 · 失步容错</em>"]
  S3["<b>Stage 3</b><br/>编队走位<br/><em>队形变换 / 互避碰 / 场地定位</em>"]
  S4["<b>Stage 4</b><br/>群体特技仿真<br/><em>失步传播 / 避碰 / 恢复</em>"]
  S5["<b>Stage 5</b><br/>进阶方向<br/><em>在线互动 / 学习式协调 / 异构群</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5
  S4 -.->|选做| Rig["单机保护与场地隔离验收后<br/>低速多机排练"]

  classDef stage fill:#2d1f3d,stroke:#9b59b6,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是已经能让单台人形跟踪参考动作、想把"很多台人形在同一个舞台上协同展演"做成完整系统的人
- 核心心智模型：群控展演不是"单机舞蹈 × N 份拷贝"——多机共享同一时间轴、同一块场地和同一份安全预算，**同步误差、队形冲突和单点失步都会被观众肉眼放大**；工程上要把"动作正确"升级为"群体正确"
- 通过 Stage 4 的失步与避碰测试即可完成 **[T3 仿真](motion-control.md#practice-evidence)**。实机排练选做，隔离与同步验证记录带回[主线 L6](motion-control.md#l6-sim2real-chain)。

**和主路线的关系：**
- 本路线是主路线 L5（RL / IL）之后偏"多机展演系统"的应用方向：单机动作基座依赖 [动作重定向纵深](depth-motion-retargeting.md) 与 [RL 纵深](depth-rl-locomotion.md)，编舞素材生产可衔接 [动作生成纵深](depth-motion-generation.md)
- 同为多机方向，[人形足球纵深](depth-humanoid-soccer.md) Stage 4 解决**对抗环境下的在线战术群控**，本路线聚焦**合作环境下的展演群控**——前者赢在实时响应，后者赢在毫秒级同步与视觉美感，两者的通信与协调工具箱大量互通
- 高动态单机特技的训练方法与 [人形拳击纵深](depth-humanoid-boxing.md)、[BFM 纵深](depth-bfm.md) 的动作跟踪谱系同源；真机部署的鲁棒性问题在 [Sim2Real 纵深](depth-sim2real.md) 展开

---

## Stage 0 全景与前置：展演任务谱系与两大范式

**先建立问题意识：群控展演到底在控什么，预编排和在线协调的边界在哪里。**

### 前置知识
- 主路线 L3–L5 水平：能在仿真里训练并跟踪一段参考动作
- 对 [locomotion](../wiki/tasks/locomotion.md) 与 [模仿学习](../wiki/methods/imitation-learning.md) 有使用级直觉

### 核心问题
- 群控展演的三类任务：**群舞**（毫秒级动作同步）、**走位**（队形定义与变换）、**特技**（高动态技能的群体编排），三者对同步精度、规划复杂度与安全预算的要求各不相同
- 两大范式的取舍：**预编排时间轴**（离线编舞 + 分布式时钟回放，舞台展演主流）vs **在线协调**（实时感知 + 角色分配，足球/作业场景主流）——展演群控大多落在前者，但走位过渡与故障兜底离不开后者
- 里程碑演进：2016 央视春晚 **540 台 Alpha 1S 群舞**（规模化预编排回放）→ 2020 Boston Dynamics "Do You Love Me"（高动态编舞单/少机）→ 2025 央视春晚 **16 台 Unitree H1《秧BOT》**（全身动控 + 激光 SLAM 定位 + 集群调度的工程集成）
- 展演群控与 [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md)（足球群控）的本质差异：合作 vs 对抗、时间轴驱动 vs 事件驱动、美感指标 vs 胜负指标

### 推荐做什么
- 看一遍 2016 Alpha 1S 群舞与 2025《秧BOT》录像，按"单机动作 / 同步机制 / 走位 / 安全"四栏拆解两者的工程含量差异
- 画一张"群舞 / 走位 / 特技"三任务对"同步精度 / 规划复杂度 / 安全预算"三轴的需求矩阵

### 推荐读什么
- [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md) — 多机群控范式总览；其"常见误区"一节正是本路线与足球群控的分界线
- [Humanoid Soccer 任务页](../wiki/tasks/humanoid-soccer.md) — 在线协调范式的对照任务
- [Unitree G1](../wiki/entities/unitree-g1.md) — 展演与科研两栖的主力平台

### 学完输出什么
- 能说清一场机器人群舞里哪些部分是预编排、哪些必须在线闭环
- 拿到一段群控展演视频能判断其技术含量层级（回放 / 定位走位 / 动态特技）

---

## Stage 1 单机动作基座：重定向、跟踪 RL 与音乐驱动生成

**群体的下限由单机决定：先让一台人形把舞蹈和特技动作跳对、跳稳。**

### 前置知识
- Stage 0 内容
- [动作重定向纵深](depth-motion-retargeting.md) Stage 0–3 水平：能把人体动捕/视频动作转成机器人参考轨迹

### 核心问题
- 舞蹈动作的来源管线：动捕 / 视频估计 → 重定向 → 物理可行化，与 [动作重定向](../wiki/concepts/motion-retargeting.md) 通用管线的差异在于**节拍对齐**与**风格保持**
- 跟踪 RL 怎么选：[DeepMimic](../wiki/methods/deepmimic.md) 谱系单段跟踪、[BeyondMimic](../wiki/methods/beyondmimic.md) 通用跟踪、[SONIC](../wiki/entities/nvidia-sonic.md) 规模化预训练各适合什么规模的曲目库；音乐条件先生成运动参考，再接跟踪器，不把 SONIC 的运动 token 接口等同于音频输入
- 音乐/文本驱动的编舞素材生产：[GENMO](../wiki/methods/genmo.md)、[HY-Motion](../wiki/methods/hy-motion-1.md) 类生成模型怎么接进"生成 → 重定向 → 跟踪"管线
- 展演动作的特殊约束：动作要"好看"而不只是"不摔"——风格奖励、动作幅度与安全裕度的平衡

### 推荐做什么
- 挑一段 10–20 s 舞蹈动捕，跑通"重定向 → 跟踪 RL → 仿真回放"全管线，统计节拍偏差
- 用音乐驱动生成模型产一段候选编舞，对比其物理可行化前后的动作保真度

### 推荐读什么
- [DeepMimic](../wiki/methods/deepmimic.md) 与 [BeyondMimic](../wiki/methods/beyondmimic.md) — 动作跟踪两代代表
- [SONIC](../wiki/entities/nvidia-sonic.md) — 规模化运动跟踪后端
- [AHEADance](../wiki/entities/paper-aheadance.md) — 流式音乐先生成 G1 参考，再由 SONIC 执行；生成器未接收机器人状态反馈，单机演示也不等于多机同步方案；2026-11-14 官方仍标 Code soon
- [GENMO](../wiki/methods/genmo.md) 与 [HY-Motion 1.0](../wiki/methods/hy-motion-1.md) — 音乐/文本驱动动作生成
- [人形参考动作数据集对比](../wiki/comparisons/humanoid-reference-motion-datasets.md) — 曲目库选型
- [Disney Olaf 角色机器人](../wiki/methods/disney-olaf-character-robot.md) — "好看优先"的展演型控制范例

### 学完输出什么
- 一条能把任意舞蹈动捕变成单机可执行策略的管线，含节拍误差报表
- 对"跟踪单段动作 / 通用跟踪 / 生成式编舞"三档方案的成本收益判断

---

## Stage 2 群舞同步：时间轴编排、时钟同步与失步容错

**群舞的核心不是动作难，而是几十台机器人的动作在毫秒尺度上"齐"。**

### 前置知识
- Stage 1 内容
- 对网络通信基本概念（组播、丢包、抖动）有直觉

### 核心问题
- 编舞时间轴的表示：动作段 + 节拍锚点 + 队形关键帧，怎么设计一份既可人工编辑又可程序校验的"总谱"
- 分布式时钟同步：PTP / 无线授时怎么把几十台机器的时间基准压到毫秒级以内；参考 [时钟同步算法](../wiki/concepts/clock-synchronization-algorithms.md) 的主时钟选举 + 偏置/漂移估计框架
- 状态广播与监控：导演台如何用 [UDP 组播](../wiki/formalizations/udp-multicast-dynamics.md) 类机制下发启停/校正命令并回收各机健康状态，丢包与迟到怎么建模
- 失步容错：单机慢半拍 / 摔倒 / 掉线时，是就地追赶、跳段对齐还是退出队形——预案要写进时间轴而不是临场即兴

### 推荐做什么
- 在仿真里起 8–16 个人形实例，用统一时间轴回放同一段舞，注入时钟偏差与随机丢包，量化"观众可见的不齐"阈值
- 给时间轴加"跳段对齐"容错逻辑，测试单机摔倒后重新入列的恢复时间

### 推荐读什么
- [时钟同步算法](../wiki/concepts/clock-synchronization-algorithms.md) — PTP / 分布式时钟统一框架
- [UDP 组播动力学](../wiki/formalizations/udp-multicast-dynamics.md) — 丢包-迟到-乱序-不一致四类随机过程
- [硬件通信与协议纵深](../wiki/overview/hub-communication.md) — 底层数据链路选型
- [Balance Recovery 任务页](../wiki/tasks/balance-recovery.md) — 摔倒恢复是失步容错的底座

### 学完输出什么
- 一份可执行的编舞时间轴格式定义 + 多机同步回放的仿真 demo
- 一张"时钟偏差 / 丢包率 → 同步质量"的定量对照表与容错预案清单

---

## Stage 3 编队走位：队形变换、互避碰与场地定位

**走位把群舞从"原地齐"升级为"移动中还齐"：队形是约束，避碰是底线，定位是前提。**

### 前置知识
- Stage 2 内容
- 轨迹规划基础（样条 / 优化式规划的基本概念）

### 核心问题
- 队形的数学表示与变换：关键帧队形 + 机器人-槽位分配（匈牙利算法类指派），怎么让 N 台机器人换队形时总行程短且无交叉
- 互避碰：无人机 swarm 的成熟工具箱（[Crazyswarm2](../wiki/entities/crazyswarm2.md) 的轨迹上传 + 碰撞避免、[EGO-Planner Swarm](../wiki/entities/ego-planner-swarm.md) 的 B-spline 局部规划、[MINCO 蜂群](../wiki/entities/paper-swarm-micro-flying-robots-in-the-wild.md) 的时空联合优化）哪些能平移到双足、哪些被"不能瞬时改向 + 会摔倒"打破
- 场地定位：动捕 / UWB / 激光 SLAM 三档精度与部署成本，舞台场景为什么常用"离线地图 + 激光定位"（《秧BOT》路线）
- 走位与舞步的耦合：全向行走命令空间（速度/航向/步频）怎么同时满足队形轨迹与节拍约束——与 [人形足球纵深](depth-humanoid-soccer.md) Stage 1 的参数化全向行走同源

### 推荐做什么
- 实现一个"两队形关键帧 + 指派 + 轨迹生成"的走位规划器，在仿真里跑 16 机换队形，统计最小机间距
- 把走位轨迹叠加到 Stage 2 的时间轴上，验证"边走边跳"时同步质量的退化量

### 推荐读什么
- [Crazyswarm2](../wiki/entities/crazyswarm2.md) — 大规模真机编队的工程参考（定位 → 轨迹 → 监控全链路）
- [EGO-Planner Swarm](../wiki/entities/ego-planner-swarm.md) 与 [Swarm in the Wild](../wiki/entities/paper-swarm-micro-flying-robots-in-the-wild.md) — 去中心化互避碰两代方案
- [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md) — 编队/站位的人形侧约束
- [LiDAR SLAM / LIO / VIO 选型](../wiki/comparisons/lidar-slam-lio-vio-selection.md) — 场地定位技术选型

### 学完输出什么
- 一个 N 机换队形的走位规划器，含指派、避碰与节拍对齐
- 能说清无人机 swarm 方法迁移到人形时哪三件事必须重做（动力学、稳定性、定位）

---

## Stage 4 群体特技：高动态技能 × 多机协同 × 安全边界

**一台机器人慢了半拍，邻机还能保持安全间距吗？先在仿真中检查故障传播和恢复条件。**

### 前置知识
- Stage 1–3 内容
- [Sim2Real 纵深](depth-sim2real.md) Stage 0–2 水平：理解高动态动作上真机的域差风险

### 核心问题
- 高动态单机特技怎么练：[KungFuAthleteBot](../wiki/entities/paper-kungfuathlete-humanoid-martial-arts-tracking.md) 的高速武术数据集 + 抗扰跟踪、[KungfuBot](../wiki/entities/paper-notebook-kungfubot-physics-based-humanoid-whole-body-cont.md) 的物理可行化、[ASAP](../wiki/entities/paper-notebook-asap-aligning-simulation-and-real-world-physics.md) 的仿真-真机动力学对齐，各解决特技链路的哪一环
- 特技的群体编排：接力式（依次空翻的波浪）、镜像式（对称武术阵）、协同式（多机搬举/对抛）三类编排对同步与安全的要求梯度
- 多机物理协作的前沿：[TeamHOI](../wiki/entities/paper-amp-survey-17-teamhoi.md) 的去中心化多人协作搬运、[TeamPlay](../wiki/entities/paper-bfm-23-teamplay.md) 的协作行为基座——从"各跳各的"到"力学耦合"的跨越
- 结合[多机协作纵深](depth-multi-robot-collaboration.md) Stage 5–6，检查动作扫过的空间、制动距离和定位误差。触发[跌倒恢复](../wiki/tasks/balance-recovery.md)后，何时能重新入列？

<a id="lab-d20"></a>

### 推荐做什么
- **四机仿真**　选一段含高动态动作的编舞，先约定最小安全间距和节拍容差。正常回放后，固定队形与初态，注入单机失步。间距不足时中止，位置和节拍均恢复后才允许入列。
- **研究对照**　在相同的时钟漂移和丢包序列下，比较整队暂停与局部跳段重同步的恢复时间和最小机间距。另做动力学对齐消融时，只在仿真中关闭对齐，保持保护机制开启。
- **实机选做**　仿真通过后，按 [Sim2Real 纵深](depth-sim2real.md) Stage 4 检查部署。先在隔离场地验证单机保护和急停，复核场地边界及多机互避后，仅用通过检查的配置做低速排练。定位丢失或人员进入隔离区时停止排练。复位后保持停机，确认隔离区清空、定位与时钟同步恢复、入列位置和间距合格，再由操作员授权重新入列。

### 推荐读什么
- [KungFuAthleteBot](../wiki/entities/paper-kungfuathlete-humanoid-martial-arts-tracking.md) — 高动态武术跟踪 + 抗扰恢复
- [KungfuBot](../wiki/entities/paper-notebook-kungfubot-physics-based-humanoid-whole-body-cont.md) 与 [KungfuBot2](../wiki/entities/paper-notebook-kungfubot-2.md) — 物理可行化的功夫技能
- [ASAP](../wiki/entities/paper-notebook-asap-aligning-simulation-and-real-world-physics.md) — 高动态技能的仿真-真机对齐
- [TeamHOI](../wiki/entities/paper-amp-survey-17-teamhoi.md) 与 [TeamPlay](../wiki/entities/paper-bfm-23-teamplay.md) — 多机物理协作前沿
- [SMPLOlympics](../wiki/entities/smplolympics.md) — 高动态技能的仿真基准
- [节庆视频到人形机器人长时舞台表演的 Sim2Real 阶梯](../wiki/entities/paper-festival-video-stage-dance.md) — 拆解仿真跟踪与真机长时演出的落差：ONNX 元数据、状态估计漂移与控制器增益切换

### 学完输出什么
- **T3 仿真**　提交正常与失步回放，列出最小机间距、超出节拍容差的邻机数、恢复时间和中止原因。间距越界或提前入列均判失败。
- **T4 实测（选做）**　按机型和控制器版本另存场地隔离、单机急停、低速多机同步及重新入列的实测与复测记录。记录复位、授权和重新动作的时刻，未经授权自行恢复即判失败。结论限于排练工况。

---

## Stage 5 进阶方向

### 前置知识
- Stage 4 的仿真验收，不要求实机排练

**方向 A：在线互动展演**
- 从固定时间轴走向观众/音乐实时驱动：现场音乐节拍提取 → 在线编舞生成 → 群体即兴，把 Stage 1 的生成模型搬到闭环里
- 关键词：[GENMO / GEM](../wiki/methods/genmo.md) 或 [AHEADance](../wiki/entities/paper-aheadance.md)（音乐→参考运动）、[SONIC](../wiki/entities/nvidia-sonic.md)（运动参考→机器人跟踪）；单机音乐条件生成之外，仍需 Stage 2 的多机时间轴与同步

**方向 B：学习式多机协调**
- 用 MARL 学走位与协作，替代手工指派与规则容错；对照 [CTDE vs 去中心化](../wiki/comparisons/ctde-vs-decentralized-marl.md) 的训练拓扑选型
- 关键词：[MARL](../wiki/methods/marl.md)、[TeamPlay](../wiki/entities/paper-bfm-23-teamplay.md)

**方向 C：异构群展演**
- 人形 + 四足 + 无人机同台：跨形态时间轴、跨尺度定位与统一安全预算
- 关键词：[Crazyswarm2](../wiki/entities/crazyswarm2.md)、[quad-swarm-rl](../wiki/entities/quad-swarm-rl.md)

**方向 D：从展演群控到作业群控**
- 展演打磨出的同步、走位与容错基建，迁移到多机巡检、协同搬运与工厂集群调度；对抗侧姊妹路线见 [人形足球纵深](depth-humanoid-soccer.md) Stage 4
- 关键词：[人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md)、[TeamHOI](../wiki/entities/paper-amp-survey-17-teamhoi.md)

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 任务谱系与范式 | [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md) |
| Stage 1 | 单机动作基座 | [BeyondMimic](../wiki/methods/beyondmimic.md) |
| Stage 2 | 群舞同步 | [时钟同步算法](../wiki/concepts/clock-synchronization-algorithms.md) |
| Stage 3 | 编队走位 | [Crazyswarm2](../wiki/entities/crazyswarm2.md) |
| Stage 4 | 群体特技仿真与失步恢复 | [KungFuAthleteBot](../wiki/entities/paper-kungfuathlete-humanoid-martial-arts-tracking.md) · [多机协作](depth-multi-robot-collaboration.md) |
| Stage 5 | 进阶方向 | [MARL](../wiki/methods/marl.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [动作生成](depth-motion-generation.md) — 群舞编排的动作来源
  - [动作重定向](depth-motion-retargeting.md) — 把编舞折到多台本体
  - [人形足球](depth-humanoid-soccer.md) — 多机战术协调的对照场景
  - [双/多机器人协作](depth-multi-robot-collaboration.md) — 跨机物理闭链搬运、MARL 与分布式车队协作主干
  - [导航](depth-navigation.md) — 编队走位与定位
- 关联知识页：
  - [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md)
  - [时钟同步算法](../wiki/concepts/clock-synchronization-algorithms.md)
  - [UDP 组播动力学](../wiki/formalizations/udp-multicast-dynamics.md)
  - [BeyondMimic](../wiki/methods/beyondmimic.md)
  - [MARL](../wiki/methods/marl.md)

## 参考来源

- [人形多机协调](../wiki/concepts/humanoid-multi-robot-coordination.md) — 群控范式与"预录时间轴 + 分布式时钟 vs 在线战术"的分界
- 2016 央视春晚 540 台 UBTECH Alpha 1S 群舞 — 规模化预编排回放的大众里程碑（本路线起点）；2025 央视春晚 16 台 Unitree H1《秧BOT》 — 全身动控 + 激光 SLAM 定位 + 集群调度的工程集成里程碑
- [KungFuAthleteBot](https://kungfuathletebot.github.io/)（arXiv:2602.13656）— 高动态武术跟踪与抗扰恢复
- [Swarm in the Wild](../wiki/entities/paper-swarm-micro-flying-robots-in-the-wild.md)（Science Robotics 2022）与 [Crazyswarm2](../wiki/entities/crazyswarm2.md) — 无人机 swarm 编队/避碰工具箱的迁移参照
- [TeamHOI](../wiki/entities/paper-amp-survey-17-teamhoi.md)（arXiv:2603.07988）— 多机物理协作的去中心化策略前沿
- [AHEADance 官方项目](https://ihcr.github.io/AHEADance/) 与 [原论文 III-E / V](https://arxiv.org/html/2611.13370v1) — 流式音乐生成与下游全身跟踪的职责边界
- [SONIC 官方项目 · Multi-Modal Control](https://nvlabs.github.io/GEAR-SONIC/) — 音乐/文本先经 GEM 生成人体运动，再由统一运动接口跟踪

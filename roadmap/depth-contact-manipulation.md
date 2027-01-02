# 接触丰富的操作任务（Contact-Rich Manipulation）

**首屏导读**：

- **为谁**：要做装配、拧螺丝、插拔等精细接触操作的人。
- **路径**　Stage 0–1 练操作基础与接触力控制，直接到 Stage 3 核验插装。需要从示范学习操作时，加读 Stage 2。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　带上 M04 关节反馈与 M09 位姿标定。从[触觉与力觉总览](../wiki/overview/hub-tactile.md)入手，画工具的受力方向，区分法向压紧与切向滑动。
- **任务选读**　位置偏差查[标定](#lab-n4)，抓住后滑落查[止滑](#lab-n5)。已有位姿与力控回路时直接做[插装核验](#lab-d10)，T3 中峰值力超限即中止，保留未插入回合。
- **研究复现**　从视觉动作块走到 [ImplicitRDP](../wiki/entities/paper-implicitrdp-visual-force-diffusion-policy.md) 的异步力反馈。固定示范、起点和时延预算，块内更新力观测能否同时改善成功率与峰值力？
- **带回主线**　给 [M12](motion-control.md#module-m12) 交对时后的位姿与力、首次接触误差和超限退出记录。实测另附标定工况。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>操作基础<br/><em>区分 prehensile / contact-rich</em>"]
  S1["<b>Stage 1</b><br/>接触力建模与控制<br/><em>Impedance / Admittance</em>"]
  S2["<b>Stage 2</b><br/>IL 用于操作<br/><em>ACT / Diffusion Policy</em>"]
  S3["<b>Stage 3</b><br/>Contact-Rich 策略进阶<br/><em>力觉核验 · 实机选做</em>"]

  S0 --> S1 -->|力控插装| S3
  S1 -->|从示范学习| S2 --> S3

  classDef stage fill:#142a3a,stroke:#27ae60,stroke-width:2px,color:#fff
  class S0,S1,S2,S3 stage
```

## 这条路径怎么用

- 已有控制器时可以先做接触与力觉核验。研究学习策略时再补模仿学习或强化学习。
- 需要了解基础动力学和控制，Python 编程熟练
- **按故障选练习**　抓取前位置就偏了，先查 [N4 标定与时序](#lab-n4)。接触后物体开始滑，做 [N5 灵巧手与触觉](#lab-n5)。要做插装，再接[预接触轨迹与力觉核验](#lab-d10)。
- 每个阶段有前置知识、核心问题、推荐做什么、学完输出什么

**和主路线的关系：**
- 操作任务与 locomotion 共享 WBC / 阻抗控制 / 接触建模基础
- 本路线大量交叉 [模仿学习纵深](depth-imitation-learning.md)，因为 contact-rich 任务现在主流方案是 IL
- 不少 Sim2Real 经验也可以从 [RL 纵深](depth-rl-locomotion.md) Stage 4 借用

---

## Stage 0 操作基础

<a id="lab-n4"></a>

### N4 视觉与三维感知 · 同一份标定能否同时用于抓取与落脚

用 [M09 的 RGB-D 相机](motion-control.md#module-m09)看一块水平标定板。先在仓库根目录运行 `python3 examples/roadmap/calibration.py`。把 [脚本](../examples/roadmap/calibration.py)里的四个标定点和三个留出点分开。标定只用两层板，插孔、地面和台阶只在最后验收。长度单位为 mm。

1. **由深度恢复位置**　相机俯视，光轴深度为原始读数乘尺度，两个焦距都是 500 px，主点为 (320, 240)。把横纵像素相对主点的偏差分别乘深度、除以焦距。按已知旋转把相机系的 y、z 取反，再加基座系平移。斜距不能直接当光轴深度。
2. **辨认参数**　板的已知高度等于相机高度减去校正深度。两层板读数相差 500 mm，高度相差 510 mm，先求出尺度 1.02，再由四点的基座系坐标估计平移 (120, −40, 1000) mm。只保留一层时应拒绝拟合。这里固定了内参和旋转，完整手眼标定另做。
3. **在留出点上排错**　打开 `runs/roadmap/n4/points.csv`。对照 `socket` 的 `xy_error`，标称值约 5.06 mm，校准后约 0.82 mm。让相机沿基座 x 正向以 120 mm/s 移动，错用曝光后 50 ms 的位姿，`late_pose` 又升到约 6.82 mm。检查这 6 mm 来自哪一项。

**T2 验收**　提交拟合值和三组留出残差。以本题 2 mm 水平误差为候选点门槛，逐组判断能否继续[接触前核验](#lab-d10)。将原表交给[感知越障](depth-perceptive-locomotion.md#lab-d28)，用同一外参检查台阶高度及边缘位置。两边都要保留失败行。

### 前置知识
- 机器人运动学基础（正逆运动学）
- 基础控制理论（PID、阻抗控制概念）
- Python + ROS 或类似框架

### 核心问题
- 什么叫"接触丰富"，和 free-space manipulation 有什么区别
- 刚性抓取和顺应性控制分别适合什么场景

### 推荐读什么
- [Manipulation](../wiki/tasks/manipulation.md)
- [Contact-Rich Manipulation](../wiki/concepts/contact-rich-manipulation.md)
- [Stanford：接触与机器人灵巧性讲座](../wiki/entities/talk-xianyi-cheng-contact-robotic-dexterity.md) — 理解接触模式为何改变动力学，以及向 Stage 1 的方向柔顺、力控和接触鲁棒性过渡。
- [Affordance（功能可供性 / 可交互性）](../wiki/concepts/affordance.md) — 把场景里的物体与部位映射为可施动的交互机会与约束
- Mason, *Mechanics of Robotic Manipulation* — Chapter 1-2

### 推荐做什么
- 列一张表：prehensile / non-prehensile / contact-rich 各举 2 个任务，并标出更适合刚性抓取还是阻抗控制
- 读完 Mason *Mechanics of Robotic Manipulation* Chapter 1–2 后，用自己的话解释阻抗控制在接触任务里解决什么

### 学完输出什么
- 能区分 prehensile / non-prehensile / contact-rich 操作
- 理解阻抗控制（impedance control）的基本原理

---

## Stage 1 接触力建模与控制

<a id="lab-n5"></a>

### N5 灵巧手与触觉 · 滑移后是否还握得住

先读[触觉与力觉总览](../wiki/overview/hub-tactile.md)。在一个指腹上区分切向滑移与法向力，其余手指的约束固定。运行 `python3 examples/roadmap/slip.py`，读 `runs/roadmap/n5/feedback.csv` 和 `summary.json`。[教学模型](../examples/roadmap/slip.py)每 20 ms 推进一拍，切向载荷超过法向力的 0.5 倍时，每多 1 N 就滑动 2 mm。累计 4 mm 立即中止。这里只比较反馈逻辑，参数不能直接用于真实手。

| 固定初态与拉力 | 用哪些已到达的信号 | 要核对的结果 |
|---|---|---|
| `pull` 第 5 拍开始滑移 | 固定 2 N、仅视觉、仅触觉、视触融合 | 视觉晚三拍，单次增量超过 0.2 mm 即报警。触觉晚一拍，连续两次超过 0.2 mm 才报警。报警后仅允许一次调至 3 N。四组累计滑移依次为 4、2.4、1.6、1.6 mm |
| `occluded` 与 `touch_loss` | 分别断开相机和触觉。融合组优先用有效触觉，触觉缺失才用视觉 | 单模态缺失时核对漏检。融合组报警延迟应分别为 40 和 60 ms。空值不能填成静止 |
| `steady`、`glare` 与 `overload` | 比较单拍触觉毛刺、假视觉位移和 1.6 N 过载 | 记录误增力。过载超过 3 N 法向力下的摩擦上限，反馈组虽报警仍须中止 |

**T3 验收**　逐回合列首次真实滑移、首次报警、误报、漏检、末端滑移量、峰值力和中止标记。把触觉冻结为持续的零读数，复查融合策略会漏掉哪类故障。进一步做多指仿真时，分别记录每根手指的接触点、法向力、相对物体位移和整手掉落，检查一个指腹止滑时物体是否仍在转动。

用[手指遥操作](depth-teleoperation.md#finger-slip)标注自动干预区间，再到[模仿学习](depth-imitation-learning.md#slip-demo)决定哪些动作可以作为示范。两处沿用相同的采样、送达与控制时钟。

### 核心问题
- 怎么建模接触力和摩擦
- 阻抗控制 vs. 导纳控制 vs. 力控有什么区别

### 推荐读什么

- [CoMaR](../wiki/entities/paper-comar.md) 与 [RevoHuman](../wiki/entities/brainco-revohuman.md)：区别名义触觉响应、三维定位与完整接触力，检查多模态采样时钟和设备标定。
- [人工第三拇指的感觉表征](../wiki/entities/paper-artificial-body-part-sensory-representation.md) — 作为人机触觉扩展，区分天然机械耦合、用户感知与主动触觉反馈，不直接等同机器人策略。
- [机器人皮肤四条路线与整手验收](../wiki/entities/article-robotics-forward-robot-skin-2026.md) — 在实际装手工况比较触觉信号、误触发、温升和长期维护。
- [Contact Dynamics](../wiki/concepts/contact-dynamics.md)
- [抓取形封闭](../wiki/concepts/form-closure.md) · [抓取力封闭](../wiki/concepts/force-closure.md) — 先用无摩擦接触判断物体运动是否受限，再用带摩擦的接触扳手判断能抵抗哪些外扰。
- [Force Control 基础](../wiki/concepts/force-control-basics.md)
- [Impedance Control](../wiki/concepts/impedance-control.md) 与 [力位混合控制](../wiki/concepts/hybrid-force-position-control.md)
- [Whole-Body Control](../wiki/concepts/whole-body-control.md)
- Hogan, *Impedance Control* (1985)
- [视觉世界模型看得出力吗](../wiki/entities/paper-visual-world-models-see-force.md)：用冻结视觉表征与轻量探针，分开测试有没有接触、力随时间怎么变以及力到底多大。
- [基于 Newton 的水弹性触觉仿真（TactileSim）](../wiki/entities/tactilesim-newton.md) — NVIDIA × Sharpa 在 Newton 中用同一水弹性压力平衡面联合推导接触力与指尖法向变形，经实物压入标定后支撑触觉策略迁移

### 推荐做什么
- 在 MuJoCo 或 Isaac Sim 中实现一个 impedance controller，完成推箱子任务
- 观察接触刚度参数对稳定性的影响

### 学完输出什么
- 能写出 impedance control 的数学形式
- 能解释 soft contact 模型（MuJoCo）vs. hard contact 的区别

---

## Stage 2 模仿学习用于操作

### 核心问题
- 有示范、可安全探索或可用仿真时，如何选择 IL、RL 与 IL 初始化后的残差/后训练组合
- ACT 和 Diffusion Policy 各适合什么场景

### 推荐读什么

- [HandCrafter](../wiki/entities/paper-handcrafter.md) — 遮挡下的单目手姿合成多视角先验，评测包含漏检；大幅 egocentric 相机运动与机器人重定向需另验。
- [hoi-world](../wiki/entities/paper-hoi-world.md)：视频与显式4D点云联合生成，手部几何恢复与物理接触控制分开。
- [Imitation Learning](../wiki/methods/imitation-learning.md)
- [Behavior Cloning](../wiki/methods/behavior-cloning.md)
- [Diffusion Policy](../wiki/methods/diffusion-policy.md) 与 [Action Chunking](../wiki/methods/action-chunking.md)
- [Bimanual Manipulation](../wiki/tasks/bimanual-manipulation.md)
- [Query：操作任务里的模仿学习](../wiki/queries/il-for-manipulation.md)
- [模仿学习接触丰富任务综述](../wiki/entities/paper-imitation-learning-contact-rich-tasks-survey.md) — 按接触感知、力/触觉表征与策略结构梳理 IL 在接触丰富操作上的方法谱系
- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT, 2023)
- [数据手套 vs 视觉遥操作](../wiki/comparisons/data-gloves-vs-vision-teleop.md) — 采集方案选型
- [FreeTacMan：无机器人视觉触觉示范采集](../wiki/entities/paper-sa-2506-01941-freetacman-robot-free-visuo-tactile-data-collect.md) — 把可穿戴示范转换为带动作标签的机器人训练集
- [FINEST](../wiki/entities/paper-finest.md) — 用等量示范验证插入纠偏的覆盖，用独立的力观测对照验证接触执行
- [SeeingTouch](../wiki/entities/paper-seeingtouch.md) — 触觉映射到相机可观测的接触表示；区分任务内评测和跨传感器迁移
- [SHEAR：单自由度力反馈接触插装示范](../wiki/entities/paper-shear-haptic-demonstration.md) — 在采集期向操作者提供 1-DOF 压缩力反馈以塑形高接触质量插装示范
- [Dex-DAgger：主动柔顺手套纠正灵巧手策略](../wiki/entities/paper-dex-dagger.md) — 在策略运行时用主动手套单指修正并借助接触反馈平滑交还控制权
- [Nimo Robotics：N1 Glove × D1 Hand 接触感知灵巧操作](../wiki/entities/nimo-robotics-contact-intelligence.md) — 匹配示教端与执行端，以视觉/触觉/声音学习工业接触技能；目前仅厂商首发资料，参数与一天部署目标待验证
- [DexVerse](../wiki/entities/paper-dexverse.md) — 100 任务 × 3 臂 × 6 手灵巧操作 benchmark；π₀.₅ / DP3 均值成功率仅 34%，暴露跨技能泛化与亚厘米接触对齐瓶颈
- [DexBench](../wiki/entities/dexbench.md) — RLWRLD × NVIDIA 工业灵巧操作开放规格：OSC 六轴诊断难度、五种 Dexterity Regime 规定能力包络，18 任务 / 55 用例 + 可采购实物；官方评测仓与 Isaac Lab-Arena 集成待发布
- [Ego2Dex](../wiki/entities/paper-ego2dex.md) — 用共享人机手部 latent 将第一人称示范迁移到灵巧操作；区分姿态重定向、目标手后训练与真机验证。
- [HandsOn](../wiki/entities/paper-handson.md) — 跨具身灵巧操作仿真平台与 benchmark（66 任务 / 18,000 条示范，Core-50 + Transfer-16）

### 推荐做什么
- 用 ACT 框架收集遥操作数据并训练一个抓取策略
- 分别改变预测 chunk 与实际开环执行前缀，记录成功率、峰值接触力与响应延迟

### 学完输出什么
- 能解释 ACT 的 action chunking 机制和 Diffusion Policy 的多模态优势
- 能设计一个 contact-rich 任务的数据采集方案

---

## Stage 3 Contact-Rich 策略进阶

### 核心问题
- 如何在 sim2real 中处理 contact-rich 任务的接触不一致问题
- 有哪些专门针对 contact-rich 的学习方法

<a id="lab-d10"></a>

### 先验证接近轨迹与力觉，再做插装

**起步只读两篇。** 先用[触觉与力觉总览](../wiki/overview/hub-tactile.md)区分传感器测到的量，再用[接触操作实践指南](../wiki/queries/contact-rich-manipulation-guide.md)选插装任务及停止条件。准备 [M04 反馈](motion-control.md#module-m04) 与 [M09 坐标标定](motion-control.md#module-m09)。

1. **预接触**　运行[规划与重规划实验](depth-motion-planning.md#lab-n2)。读 `runs/roadmap/n2/trajectory.csv` 的 `scenario=reroute`，在本例确认全程最小净距至少 4 mm、末帧误差不超过 1 mm、末速不超过 1 mm/s。`handoff.json` 的 `reroute.status` 还须为 `ready`，才可把基座系 `final_xy_m` 用作候选平面位置。接入插装时另定高度与朝向，复核臂杆和工具碰撞，接触力单独验收。
2. **调零与补偿**　区分传感器零偏和工具自重。用多组无外接触姿态估计偏置，按工具质量、质心和当前姿态扣除重力扳手，避免重复扣除已在调零时计入的负载。用未参与标定的姿态检查空载残差，再用已知载荷核对符号和量值。
3. **力与时钟**　设 R 把传感器系转到工具系，p 为工具原点指向传感器原点的向量，均用工具系表达。补偿后有 `F工具 = R F传感器`、`τ工具 = R τ传感器 + p × F工具`。按采样时刻对齐位姿、力与动作，报告时间偏移及插值方法。
4. **T3 验收**　在仿真插装中分别注入固定零偏和两拍时间错位，按预先固定的力阈值和持续时间检测接触。对照仿真真值，提交校正前后的接触时刻误差、峰值力及漏检次数。同步示范交给[模仿学习](depth-imitation-learning.md)。T4 另交多姿态空载残差、已知载荷误差与实测峰值，注明载荷和保护范围。

**研究对照**　对同一组插装起点与传感延迟，比较仅视觉和视觉加力反馈的成功率及峰值力，保留超限中止的回合。

### 推荐读什么
- [XOS9000 NIST 装配板演示（草稿）](../wiki/entities/xos9000-nist-assembly-demo.md) — 单卡半小时作者自述，完整原帖和重复验证缺失；与 AlphaNIST 的任务覆盖及物理验收区分。


- [SoftSkill](../wiki/entities/paper-softskill.md)：柔性手离散原语与分阶段真机在线RL，核对环境适配和未见物体的协议。

- [TouchOrPose](../wiki/entities/paper-touchorpose.md) — 同估计姿态、不同压力帧对与独立动捕审计，区分视觉力觉捷径、排序增益与实际接触力测量。

- [OmniReset](../wiki/entities/paper-omnireset.md) 与 [SGS](../wiki/entities/paper-sgs-2610-12465.md) — 区分接触初态覆盖、自适应采样和真实部署成功率；UWLab Newton 版提供 UR7e 训练与视觉蒸馏入口。
- [Metamorphysics MMP SGS UWLab](../wiki/entities/paper-metamorphysics.md) — 专用接触物理核与 reset/示范课程节省样本，两套仿真固定起点验收；区分同 GPU 吞吐与端到端异构硬件时长。

- [ALK Retarget](../wiki/entities/paper-alk-keypoint-retargeting.md) — 单示范关键点锚定、有界配准和接触柔顺执行。

- [COLD](../wiki/entities/paper-cold.md) — 比较仿真 RL 轨迹回放、真机诊断与跨回合几何修正，不把首次完整回合当作成功率。

- [SuTaR](../wiki/entities/paper-sutar.md) — 通过训练期代理模型搜索并验证触觉残差目标，部署移除搜索；区分已公开仿真检查点与真机权重。

- [DexTrust](../wiki/entities/paper-dextrust.md) — 用接触门控决定残差 RL 可相信的参考，区分接触前手物距离和接触后物体运动。

以下按任务选读。做腕部力控先查力觉标定与插装，做灵巧抓取再查指端触觉和滑移，设计策略时按传感模态选论文。
- [FAKP：视觉关键点与触觉预测工具传力](../wiki/entities/paper-force-aware-keypoint-policies.md) — 夹钳留出测试，区分工具几何、接触状态与动作结果。

- [WISP](../wiki/entities/paper-wisp-weight-space-programming.md) — 对照直接写小网络权重与逐拍查询 VLM：Allegro V5 真机 20 Hz 本地触觉闭环；项目版附录表 III 给出最终网球策略 846 参数，4 次开发试跑与独立 30 次评测分开。
- [Fan Shi：仿真回归（IEEE RAS TCOptRob）](../wiki/entities/talk-fan-shi-simulation-is-back-tcoptrob-2026.md) — 分开看衣物接触保真、部署时 MPPI 修正，以及置信度门控进度奖励。
- [Lagrange](../wiki/entities/paper-lagrange.md) — 用 Franka 的杂物堆消融检查密集接触场景是否因容量不足被选择性丢样。
- [FBI](../wiki/entities/paper-sa-2508-14441-fbi-learning-dexterous-in-hand-manipulation-with.md) — 用点云场景流估计密集接触，和实测触觉输入做对照。
- [VLA-Touch](../wiki/entities/paper-sa-2507-17294-vla-touch-enhancing-vision-language-action-model.md) — 分别用触觉描述修正高层计划、用插值控制修正低层动作。
- [Reactive Diffusion Policy (RDP)](../wiki/entities/paper-sa-2503-02881-reactive-diffusion-policy-slow-fast-visual-tacti.md) — 慢频潜空间视觉扩散策略 + 快频触觉/力矩反馈闭合控制（`xiaoxiaoxh/reactive_diffusion_policy` 已开源完整采集、训练与真机推理链）。
- [ImplicitRDP：视觉和力的异步扩散策略](../wiki/entities/paper-implicitrdp-visual-force-diffusion-policy.md) — 对照显式慢快架构，核对 chunk 内使用新力反馈的条件。
- [Toccata](../wiki/entities/paper-toccata.md) — 用可微接触世界模型训练灵巧手跟踪；对比 PPO 时分别报告成功率和预算。
- [CaTS](../wiki/entities/paper-cats-tactile-supervisor.md) — 对照示范提供的阶段计划、共享的触觉模式和运行时监督规则，逐层定位接触失败。
- [DexMimicAnything](../wiki/entities/paper-dexmimicanything.md) — 学单一手物跟踪器，将局部接触几何与可微世界模型用于未见工具；先分清预录跟踪与在线遥操。
- [触觉与力觉（知识链汇总）](../wiki/overview/hub-tactile.md) — 回查力觉、触觉的传感与控制分工
- [Tactile Sensing](../wiki/concepts/tactile-sensing.md) 与 [视触融合](../wiki/concepts/visuo-tactile-fusion.md)
- [触觉 Scaling：跨硬件接触经验如何复用](../wiki/comparisons/tactile-scaling-data-infrastructure-2026.md) — 先检查六类传感器的物理可观测性、标定/时序/安装与数据事件覆盖，再选择 FTP-1、LingBot-Touch 等表征及 T-Rex 高频反馈路线。
- [视觉触觉智能综述（VBTS Survey，arXiv:2608.15490）](../wiki/entities/paper-vision-based-tactile-intelligence.md) — 以传感器硬件三轴、触觉学习层次、数据/仿真和 Sim2Real 为地图，先选接触观测需求，再选传感器与策略结构
- [触觉阻抗控制](../wiki/methods/tactile-impedance-control.md) 与 [In-Hand Reorientation](../wiki/methods/in-hand-reorientation.md)
- [UHAS 统一手部动作空间](../wiki/methods/uhas-unified-hand-action-space.md) — 规范球几何形变动作表示 + 级联 IK，单一 PPO 策略跨 Allegro / LEAP / Shadow 零样本迁移
- [Query：接触丰富操作实践指南](../wiki/queries/contact-rich-manipulation-guide.md)
- [Query：RL 中的触觉反馈](../wiki/queries/tactile-feedback-in-rl.md)
- [Demo Data Collection Guide](../wiki/queries/demo-data-collection-guide.md)
- [ForceHarness｜冻结多模态模型的力觉物理接口](../wiki/entities/paper-forceharness-2611-21099.md) — ForceHarness 为不更新权重的多模态模型提供自终止力控制原语和带不确定性的力觉物理量摘要，让接触阶段由快速局部控制闭环完成，再由慢速模型进行任务规划。（原文 arXiv:2611.21099；详见开放和实测边界）。
- [Contact Harness｜VLM 智能体的局部柔顺力控闭环](../wiki/entities/paper-contact-harness.md) — 冻结 VLM 秒级决策阶段并由本地柔顺控制用实时力反馈修正位姿，附 Contact-4 仿真基准
- [M²AdaptVLA](../wiki/entities/paper-m2adaptvla.md) — 联合视觉与力觉记忆，并用力矩预测误差适应接触变化。
- [ForceSteer](../wiki/entities/paper-forcesteer.md) — 冻结 VLA、力历史分块噪声引导和自适应导纳阻尼联合真机强化学习，比较接触力与任务成功率。
- [AVAIL｜用视觉里程碑引导真机灵巧操作](../wiki/entities/paper-avail-dexterous-manipulation-from-images.md) — 在四指手上把抓取、掉落后重抓与接触操作分成可反复练习的子技能，对照固定顺序与观测驱动切换。
- [PyRUA-Dex](../wiki/entities/paper-pyrua-dex.md) — 把编码 Agent 的任务探索转为可独立执行的双手程序策略；当前 dex 分支仅提供介绍与示意图。
- [LEAP](../wiki/entities/paper-leap-lean-as-policy.md) — 用 Lean 规范明确接触和任务条件，比较执行前证书、概率估计与真实任务成功率。
- [mjlab_hand｜六种灵巧手的 RL 操作任务与 ContactExplorer](../wiki/entities/mjlab-hand.md) — 可从抓取与手内旋转开始，进一步对照双手交接、保定球、转盘、三球杂耍；README 提供训练、回放和分类评测入口，注意任务间指标不直接可比。
- [PSR（预测式接触感觉运动表征）](../wiki/entities/paper-psr-vla.md) — 先预测 F/T、关节 effort 与位移，再跨层注入 π0.5；核对六类真机任务与传感同步。
- [Co-VLA（双臂协同）](../wiki/entities/paper-co-vla.md) — 用共享/残差动作分解与 LAC 处理交接同步；与接触动力学感知 PSR 互补。
- [XHAND 1 Pro-U：DexUMI 兼容灵巧手](../wiki/entities/xhand-1-pro-u.md)：对齐外骨骼示教关节与五指手动作映射。
- [Diffusion-Based Impedance Learning｜扩散式阻抗学习](../wiki/entities/paper-diffusion-based-impedance-learning-2509-19696.md) — 由外力条件扩散模型重建 sZFT，再按能量与任务方向在线调刚度，比较圆柱/方/星形 peg-in-hole 的接触泛化。
- [Functionally Compliant Humanoid Whole-Body Manipulation｜功能性柔顺的人形机器人全身操作](../wiki/entities/paper-learning-functional-compliance.md) — WBC² 与力反馈标量刚度函数；比较 G1 接触任务及刚度范围。
- [𝒩₀-Foundation](../wiki/entities/paper-n0-foundation.md) — 连接 TacUMI/真机多本体视触觉采集、NeoForce 三轴力场表征与 NeoReal/NeoSim 接触评测；适合开展触觉数据到策略的完整链路实践。
- [ContactMimic](../wiki/entities/paper-contactmimic.md) — 在 keypoint tracking 外显式跟踪 per-body 接触指令，G1 真机验证 contact controllability，无需任务专用奖励即可搬箱
- [FastGrasp](../wiki/entities/paper-fastgrasp-mobile-dexterous-grasping.md) — CVAE 点云抓取引导 + 全身 RL + 二值触觉反馈的移动高速灵巧抓取 sim2real
- [TipDex-VTLA](../wiki/entities/paper-tipdex-vtla.md) — 以光照敏感性估计视觉可靠性，联合时间与命令一致的触觉核验，修正尚未执行动作。
- [TouchWorld](../wiki/entities/paper-touchworld-tactile-foundation-dexterous-manipulation.md) — 预测–反应式触觉基础模型：触觉世界模型预测接触子目标 + TRT 高频残差，人形长程六任务真机成功率 65.0%（干净）/ 53.7%（人为扰动）
- [VTAM v2](../wiki/entities/paper-sa-2603-23481-vtam-video-tactile-action-models-for-complex-phy.md) — 单触觉流融入预训练视频世界模型，以 flow-force proxy 强化接触敏感性；xArm6/GelSight 与 Flexiv/Xense 实机对照。
- [4DTac](../wiki/entities/paper-4dtac.md) — 仿真特权几何监督训练伪触觉 renderer，接入 Flex-π 多流 WAM；区分本体无触觉硬件、预训练触觉先验与真机显著性。
- [DexTacWAM](../wiki/entities/paper-dextacwam.md) — 十指触觉压缩与预测式接触建模，对比「只有当前触觉输入」与「预测未来接触」的受控消融。
- [REGRIND](../wiki/methods/regrind-retargeting-guided-rl.md) — 单次人手–物体动捕重定向 + 残差 RL 跟踪物体关键点，零样本部署 LEAP/WUJI 完成剪刀、螺丝刀等 contact-rich 工具操作
- [ADEPT](../wiki/entities/paper-adept-dexterity.md)（NVIDIA/密歇根）— 16 primitive reposing RL 预训练 + BC/critic-warmup/conservative PPO 后训练 + 两阶段 vision distill；Kuka–Allegro 与 Flexiv–Sharpa zero-shot 真机，触觉 8/10 vs 纯视觉 3/10；代码 Coming soon
- [Blind Grasp Reflex](../wiki/entities/paper-blind-grasp-reflex.md) — 臂部到达与手部接触控制解耦：20-DoF 手策略仅用关节位置/命令误差历史做本体感觉抓取并输出抓取分数；仿真含 92% 动态抓取，官方代码待发布
- [Distributed Whole-Arm Interaction（软臂全臂接触）](../wiki/entities/paper-distributed-whole-arm-interaction-soft-robot.md) — 嵌入式 IMU 本体感觉历史驱动循环 RL，混合刚柔机械臂盲式全臂接触
- [TouchScale](../wiki/entities/touchscale.md) — 统一穿戴式采集的人类视觉-触觉交互数据集（论文约 500 h，HF 当前发布 100 h）
- [SpectRobot](../wiki/entities/paper-spectrobot-single-point-tactile.md) — 把高带宽单点传感信号转成时频图，让视觉编码器读取接触历史。
- [Norm2Tex](../wiki/entities/paper-norm2tex.md) — 把法线纹理转成高度信息，在触觉渲染前修改深度图，为现有模拟器增加高频表面细节。
- [Berkeley QUAD Hand](../wiki/entities/paper-berkeley-quad-hand.md) — 用非对称驱动和柔顺耦合让不同手指分工，兼顾灵巧与持续握力，并控制体积与发热。
- [CoDance](../wiki/entities/paper-codance.md) — 双人舞视频构造双手受力感知片段，多连杆顺应增强 + RL 使 G1 跟随舞伴时对接触力作出让步
- [DexGO：换握与物体重定位](../wiki/entities/paper-dexgo.md) — 15 任务先修图和按任务退火，核对手物目标、逐维 actor 接口、仿真判据与真实硬件差异。
- [Sequential Dexterity](../wiki/entities/paper-sequential-dexterity.md)（CoRL 2023）— 双向优化串联搜索、翻转、抓取、插入等灵巧手子策略，用下游可行性反向调整上游终态（`sequential-dexterity/SeqDex` 已开源）
- [SpatialDex](../wiki/entities/paper-reconstruction-augmented-bimanual-pretraining-rgb-human-video.md) — 从纯 RGB 人类视频重建对齐三维场景与手部运动并预训练，再用目标机器人 RGB-D 示范微调双臂手腕与手指策略（`grillab/SpatialDex` 已开源仿真评测与权重）
- [Tacinf](../wiki/entities/paper-tacinf.md) — 统一触觉、动作与力接口，连接 Tabero 仿真、VTLA 后训练、Tacumi 手持示教与 Taco 配对 Sim2Real 评测（`xiangixn/Taco` 已开源）
- [BAVO-Bench](../wiki/entities/paper-bavo-bench.md) — 操作中插入外部遮挡的主动视觉基准与 A-FAR 双臂观察/操作联合策略（`HCPLab-SYSU/BAVO-Bench` 已开源）
- [RoboPSer](../wiki/entities/paper-robopser.md) — 真机失败诊断 + 学习式接触补偿仿真 + 真机残差 RL 迭代校正高动态指间换位
- [TIPO / VISTA](../wiki/entities/paper-tipo-physical-transformation-tracking.md) — 从装拆视频提取部件状态图，为多步装配提供候选视觉证据，不替代力觉与到位确认
- [TouchHub：人类手套到灵巧手的触觉重定向](../wiki/entities/paper-touchhub.md) — 将手套接触位置与响应映射到机器人触觉阵列，免重训转换训练期触觉信号
- [ContactForge：共享接触世界模型摊薄灵巧技能成本](../wiki/entities/paper-contactforge.md) — 让独立技能策略共享显式预测手物接触的可微世界模型
- [DexReach：任务驱动全身抓取与在线接触安全过滤](../wiki/entities/paper-dexreach.md) — 在实际臂姿下重求手指接触与可承受力，并联动转运规划与在线约束过滤
- [TACT：触觉反馈调节生成动作的抓力](../wiki/entities/paper-tact.md) — 区分同一抓法内的力度调节、异步动作块生成与触觉快环；对照直接加入触觉输入的策略。
- [Touch in the Loop：分层视触觉世界动作模型](../wiki/entities/paper-touch-in-the-loop.md) — 结合 TouchAtlas（32,081 条轨迹 / 26 种接触行为）的分层视触觉 WAM 富接触操作
- [REVEAL：灵巧手在手操作中的主动视觉探索](../wiki/entities/paper-reveal-inhand.md) — 面向遮挡物体状态辨识的智能体式在手翻动探索（arXiv:2612.16866）
- [MorphMPC：可微接触 MPC 跨本体灵巧操作迁移](../wiki/entities/paper-morphmpc.md) — 从人类示范复用物体运动与接触意图，按实测状态闭环求解目标手控制
- [LiteVA：实时工业操作的紧凑任务条件策略](../wiki/entities/paper-liteva.md) — 面向节拍敏感工业接触场景的轻量化视觉动作块策略
- [KlaskTron-IL](../wiki/entities/paper-klasktron-il-adversarial-benchmark.md) — 用接触丰富的双人对局对照 BC 离线拟合与闭环表现，再核查策略的执行器限幅和真机迁移。
- [Discovery of Action Abstraction](../wiki/entities/paper-discovery-of-action-abstraction.md) — ELBO 耦合条件动作重构与进度对齐 B 样条运动模板，无监督发现可复用技能并用 GRU 因果路由驱动多专家执行（RoboTwin 90.7%）。
- [ForceWorld](../wiki/entities/paper-forceworld.md) — 无传感器电机电流外力矩代理与多视角 RGB 在 Wan DiT 联合去噪，穿模率 65%→5%，力感知策略闭环评测 Pearson r=0.956。
- [Dex-S0](../wiki/entities/paper-dex-s0.md)（Amazon FAR）— 以语义技能 token、粗略 2 s 腕部轨迹与裁剪腕部深度驱动 Rectified Flow DiT 修正接触误差，无需配对数据即可让 GPT-6 Astra 在真机工具任务从 0/5 升至 ≥4/5（未公开代码）。
- [Dataset as Policy (DaP)](../wiki/entities/paper-dataset-as-policy.md)（Sharpa / NTU）— 将 SharpaDex v1.0（300 h 双 22-DoF 触觉手）按 1 N 接触变化切为片段图，编码智能体经视觉与触觉闭环零训练组合新任务（80% vs RAX 18% / $\pi_{0.5}$ 0%），并可自举数据微调 $\pi_{0.5}$。
- Luo et al., *DEFT: Dexterous Fine-Grained Manipulation Transformer* (2024)

### 推荐做什么
- 先在仿真核对传感时序和停止条件。有获准使用的受保护台架时，选做 ACT 部署并记录六维力与力矩。
- 分析失败案例，找出接触力误差模式

### 学完输出什么
- 能识别 contact-rich sim2real 迁移的主要瓶颈
- 将力觉校验结果、峰值力和失败时序交给 [M12](motion-control.md#module-m12)，据此设计力反馈修正并复测。

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 区分 prehensile / contact-rich | [Contact-Rich Manipulation](../wiki/concepts/contact-rich-manipulation.md) |
| Stage 1 | 阻抗 / 导纳 / 力控 | [Impedance Control](../wiki/concepts/impedance-control.md) |
| Stage 2 | IL 用于操作 | [Imitation Learning](../wiki/methods/imitation-learning.md) |
| Stage 3 | 预接触、力觉标定与插装验收 | [Query：接触丰富操作实践指南](../wiki/queries/contact-rich-manipulation-guide.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [模仿学习](depth-imitation-learning.md) — contact-rich 任务现在的主流方案是 IL
  - [遥操作](depth-teleoperation.md) — 示范采集与手指接触保持
  - [Loco-Manipulation](depth-loco-manipulation.md) — 本路线向「移动中操作」的扩展
  - [双/多机器人协作](depth-multi-robot-collaboration.md) — 本路线向跨机器人闭链协作与协同物体搬运的扩展
  - [动作重定向](depth-motion-retargeting.md) — 灵巧手交互重定向的邻接路线
- 关联知识页：
  - [Manipulation](../wiki/tasks/manipulation.md)
  - [Contact-Rich Manipulation](../wiki/concepts/contact-rich-manipulation.md)
  - [Bimanual Manipulation](../wiki/tasks/bimanual-manipulation.md)
  - [Imitation Learning](../wiki/methods/imitation-learning.md)
  - [Behavior Cloning](../wiki/methods/behavior-cloning.md)
  - [Query：接触丰富操作实践指南](../wiki/queries/contact-rich-manipulation-guide.md)

## 参考来源

- [Manipulation](../wiki/tasks/manipulation.md)
- [Contact-Rich Manipulation](../wiki/concepts/contact-rich-manipulation.md)
- [Contact Dynamics](../wiki/concepts/contact-dynamics.md)
- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT, 2023)
- Hogan, *Impedance Control* (1985)
- Mason, *Mechanics of Robotic Manipulation*

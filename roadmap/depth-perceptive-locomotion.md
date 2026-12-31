# 感知越障（Perceptive Locomotion）

**首屏导读**：

- **为谁**：想让机器人看着地形上楼梯、跨障碍、跑酷的人。
- **路径**：Stage 0–4 · 盲走基线与适用地形 → 感知与地形表征 → 感知策略训练 → 越障进阶 → 导航整合与失效回退。可在仿真中完成，真机验证选做。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支。

## 按目标选读

<a id="study-guide"></a>

- **起步**　备好相机内参与带尺度的深度点，读[地形表征](../wiki/concepts/terrain-latent-representation.md)。先算台阶两侧的高差，检查做差时抵消了哪些定位误差。别漏测台阶边缘的水平偏差。
- **任务选读**　仅有 CPU 可先做[台阶几何核对](#lab-d28)（T2），边缘超差就标未知。完整仿真从 Stage 0 盲走分级开始，取得越障策略后再做 Stage 4 回退测试（T3）。
- **研究复现**　从高程图直接编码走到 [AME 的注意力编码](../wiki/entities/paper-ame-attention-based-map-encoding.md)。固定训练步数、地形种子和相机延迟，遮挡边缘后失足率还能降低吗？
- **带回主线**　把可通行范围、失足回放和回退次数交给 [M07](motion-control.md#module-m07)。只验过几何时标明步态未测。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>盲走基线<br/><em>可通行条件与失败地形</em>"]
  S1["<b>Stage 1</b><br/>感知与地形表征<br/><em>深度相机 / 高程图 / latent</em>"]
  S2["<b>Stage 2</b><br/>感知策略训练<br/><em>Teacher-Student / 地形课程</em>"]
  S3["<b>Stage 3</b><br/>越障进阶<br/><em>楼梯 / 离散地形 / 跑酷</em>"]
  S4["<b>Stage 4</b><br/>导航与回退<br/><em>限速盲走 / 停稳重规划</em>"]

  S0 --> S1 --> S2 --> S3 --> S4
  Geometry["CPU 单项练习<br/>两层标定板"] -. "仅验证几何" .-> S1
  S0 -. "复用地形分级表" .-> S4

  classDef stage fill:#142a3a,stroke:#e74c3c,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4 stage
```

## 这条路径怎么用

- 目标读者是已经能在平地上训出 RL locomotion 策略、想让机器人"带眼睛"过复杂地形的人
- 训练支路需要 [RL 纵深路线](depth-rl-locomotion.md) Stage 0–2 的水平，能在仿真里训练一个盲走策略。只做 Stage 1 的几何核对时，可用 N4 提供的标定点。
- 每个阶段有前置知识、核心问题、推荐做什么、学完输出什么

**和主路线的关系：**
- 感知越障是主路线 L5（RL locomotion）之后最主流的进阶方向之一，对应 L7.1 感知层的实战化
- 训练侧大量复用 [RL 纵深](depth-rl-locomotion.md) 的 sim2real 经验（DR、延迟、状态估计）
- 楼梯/离散地形的落脚点逻辑与 [传统模型控制纵深](depth-classical-control.md) 的 footstep planning 一脉相承

---

## Stage 0 盲走基线（本体感知 locomotion）

**盲走（blind locomotion）依靠关节编码器、IMU 等本体感知行走。先把它作为对照基线，再验证哪些地形和速度允许把它用作退路。**

### 前置知识
- [RL 纵深路线](depth-rl-locomotion.md) Stage 0–2：PPO、reward 设计、能在仿真训练 locomotion
- 了解 [legged_gym](../wiki/entities/legged-gym.md) 或 Isaac Lab 训练管线

### 核心问题
- 盲走策略靠什么"感知"地形（本体感知历史隐式估计接触与坡度）
- 盲走在哪些坡度、台阶和缝隙条件下容易失足？前方支撑面未知时，本体感知能提供哪些信息？
- Privileged training（特权学习）如何让策略从仿真真值学到可部署的估计

### 推荐读什么

- [Terrain Adaptation](../wiki/concepts/terrain-adaptation.md)
- [Privileged Training](../wiki/concepts/privileged-training.md)
- [Curriculum Learning](../wiki/concepts/curriculum-learning.md)
- [ANYmal](../wiki/entities/anymal.md) — RSL 盲走与野外行走工作线
- [DreamWaQ](../wiki/methods/dreamwaq.md) — CENet 从本体历史想象隐式地形并估计体速，无外感知单阶段 PPO 盲走基线

### 推荐做什么
- 在 legged_gym / Isaac Lab 里用课程学习训一个能过粗糙地形的盲走策略
- 在仿真中固定起点、速度和载荷，对比盲走基线与能读取地形真值的策略。按平地、坡面、台阶边缘和缝隙记录失足、滑移和从发出停步指令到站稳的距离。

### 学完输出什么
- 一个能在随机粗糙地形上稳定行走的盲走策略
- 一份供 Stage 4 使用的地形分级表。按速度和载荷列出已验证可通行、测试失败和未验证的工况，附停稳距离、通过判据和失败回放。

---

## Stage 1 感知与地形表征

### 前置知识
- 做几何核对时，能用相机内参把深度像素反投影到三维空间，并用外参变换到机器人坐标系。继续训练和评估越障策略时，再带上 Stage 0 的地形分级表。

<a id="lab-d28"></a>

### 用同一份标定检查台阶

沿用[接触操作的 N4 标定](depth-contact-manipulation.md#lab-n4)与 `runs/roadmap/n4/points.csv`。按 `case` 配对 `step` 和 `floor`，冻结标定参数，不用地形真值重拟合。

1. 以 `step.z_est − floor.z_est` 估计台阶高度，减去真值 102 mm。标称、校准、错用位姿的有符号误差依次为 −3、−1.02、−1.02 mm。再单列两点各自的绝对高度误差，解释为什么平移偏差可能在做差时消失。
2. 以 `step` 为台阶边缘标记，对照三组的水平误差。错用位姿时，边缘沿 x 移动约 6 mm，高差仍然合格。比较[插孔定位误差](depth-contact-manipulation.md#lab-n4)，查明哪个量随时间偏移改变。

**T2 验收**　练习中同时要求高差误差绝对值不超过 2 mm、边缘水平误差不超过 3 mm。任一超限就把候选落脚区标为未知，保留失败行。通过这两个几何检查后，仍须在仿真中验证足底覆盖、足尖净空和失效回退。

### 核心问题
- 深度相机和 LiDAR 各适合什么场景（视场、精度、功耗、纱窗/反光失效模式）
- 高程图（elevation map）和端到端深度输入各有什么取舍
- 地形 latent 表征为什么比原始点云/深度图更好训练

### 推荐读什么
- [Terrain Latent Representation](../wiki/concepts/terrain-latent-representation.md)
- [AME：注意力高程图编码](../wiki/entities/paper-ame-attention-based-map-encoding.md) 与 [AME-2 深读笔记](../wiki/entities/paper-notebook-ame-2-agile-and-generalized-legged-locomotion-vi.md) — CNN + 本体条件 MHA 聚焦下一落脚可行区域，ANYmal-D 与 GR-1 上验证稀疏地形泛化与可解释注意力
- [Attention 落足点优化](../wiki/methods/attention-foot-placement.md) — 在感知地形表示上用注意力机制选择可行走区域的方法主题页，AME 为其代表实现
- [Sensor Fusion](../wiki/concepts/sensor-fusion.md)
- [State Estimation](../wiki/concepts/state-estimation.md)
- [LiDAR 与深度相机选型及融合](../wiki/comparisons/lidar-depth-camera-selection.md) — 脚前地形的近距覆盖、细障碍与传感器同步。
- [LiDAR SLAM / LIO / VIO 选型](../wiki/comparisons/lidar-slam-lio-vio-selection.md)
- [Query：感知 backbone 选型](../wiki/queries/perception-backbone-selection.md)
- [Query：Attention 落足点优化与稀疏地形感知行走选型](../wiki/queries/attention-foot-placement-selection.md) — 对比 2.5D 高程建图与可解释 foothold 注意力编码的跨地形零样本泛化边界
- [MDA](../wiki/entities/paper-mda-depth-ambiguity.md) — 用每像素多峰深度估计减少边缘飞点。先在目标场景核对绝对尺度、薄结构和天空等失效条件，越障表现另做闭环验收。
- [BriLL：缩小人形运动中 LiDAR 高度图的仿真与实机差异](../wiki/entities/paper-brill-lidar-locomotion.md) — 将不可靠的地形绝对高度与局部可走几何分开建模，以机载 LiDAR 支撑感知行走（arXiv:2612.16671）

### 推荐做什么
- 在仿真中把深度图投成机器人系高程图，按采集时刻对齐机身位姿。用已知台阶核对边缘位置和高度，标出未观测、被遮挡或已过期的区域。
- 对比"高程图输入"和"深度图直接输入"两种观测的训练收敛速度

### 学完输出什么
- 一张带时间戳和有效区域标记的高程图，能分清实测栅格和插值补洞，保留边缘定位误差供 Stage 4 设置安全余量。
- 能为给定平台（人形/四足、室内/野外）选出合理的感知配置

---

## Stage 2 感知策略训练（Teacher-Student / 地形课程）

### 核心问题
- 为什么感知策略主流用 teacher-student：teacher 看仿真真值地形，student 只看噪声化的相机/高程图
- 地形课程怎么设计（难度递进、地形种类配比、reset 策略）
- 感知噪声怎么在仿真里建模（深度噪声、遮挡、延迟、自遮挡）

### 推荐读什么

- [Privileged Training](../wiki/concepts/privileged-training.md)
- [Procedural Terrain Generation](../wiki/concepts/procedural-terrain-generation.md)
- [InfiniteDiffusion / Terrain Diffusion](../wiki/entities/paper-infinite-diffusion-terrain-diffusion.md) — 学习式程序化地形的生成侧新工具（SIGGRAPH 2026，无界流式生成）
- [Domain Randomization](../wiki/concepts/domain-randomization.md)
- [DreamWaQ++](../wiki/entities/dreamwaq-plus.md)
- [Terrain-Grounded Imagination](../wiki/entities/terrain-grounded-imagination.md) — 在短世界模型轨迹中反传策略梯度，保留显式地形查询；对照 G1 高程图与 ANYmal-D 三维接触。
- [PIE：感知一阶段鲁棒行走](../wiki/methods/pie-perceptive-locomotion.md) — 单阶段视觉跑酷框架，深度图+本体经多头估计器输出显式高度图与隐式环境表征，与两阶段 teacher-student 路线对照
- [CTS-MoE 平滑地形过渡](../wiki/entities/paper-cts-moe-keeping-jerk-in-check.md) — 比较感知软路由的共享动作专家与硬切换、固定教师蒸馏；关注跨地形边界 jerk、任务独立 critic 与 PopArt。
- [Teacher-Student 与 DAgger 训练](../wiki/methods/teacher-student-dagger-training.md) — 特权教师蒸馏可部署学生的通用范式，本 Stage teacher-student 感知策略路线的方法页
- [P³](../wiki/entities/paper-p3.md) — 指出 DreamWaQ/PIE 等主流 VAE-PPO 感知策略训练难收敛的根因是单样本似然误把分量高斯当边缘策略；用多样本边缘化（MM）修正后训练诊断保住率 64.6%→100%，比最强 MC-only 少 20%+ 收敛步，MuJoCo 与 G1 真机均最优；官方仓开源 Isaac Lab + rl_p3 训练/评测脚本
- Miki et al., *Learning Robust Perceptive Locomotion for Quadrupedal Robots in the Wild* (2022)

### 推荐做什么
- 把 Stage 0 的盲走策略升级为 teacher-student：teacher 用地形真值高度采样点，student 用带噪高程图蒸馏
- 用程序化地形生成一套楼梯 + 台阶 + 缝隙课程，观察课程顺序对成功率的影响

### 学完输出什么
- 一个在仿真里能看着高程图上楼梯的 student 策略
- 对感知噪声建模和课程设计的第一手直觉

---

## Stage 3 越障进阶（楼梯 / 离散地形 / 跑酷）

### 核心问题
- 楼梯与离散地形（梅花桩、缝隙）为什么比坡地难一个量级（落脚点是硬约束）
- 跑酷类工作怎么把"选落脚点"隐式塞进端到端策略（Extreme Parkour 的内积 reward、waypoint 引导）
- **规划引导型**（DCM/落脚点监督进奖励）与 **端到端感知策略** 各解决什么问题、部署侧各保留什么
- 人形和四足在感知越障上的差异（质心高、视野盲区、双足支撑域小）

### 推荐读什么

- [Forget-Me-Not](../wiki/entities/paper-forget-me-not.md)：对照短窗与长时视觉记忆，检验已离开视野的踏石在等待、倒退和搬箱时能否复用。
- [G1-SSR 双向台阶](../wiki/entities/g1-ssr.md)：前视深度与地形记忆支持倒退，比较新旧观测接口。
- [Super Visual Mimic](../wiki/entities/paper-super-visual-mimic.md)：共享运动解码器联合训练特权跟踪与视觉策略；区分跨仿真与真机部署。
- [InstinctMJ SuperMimic](../wiki/entities/instinctmj-supermimic.md)：区分仿真渲染深度、模型预测深度潜变量与独立 AMP 目标跑酷。

- [ViSiR-Parkour](../wiki/entities/paper-visir-parkour.md) — 对照地形重分配、双目度量深度和 A2 真机定量评测，另读野外演示边界。
- [楼梯与障碍感知 locomotion 任务枢纽](../wiki/tasks/stair-obstacle-perceptive-locomotion.md) — 本方向论文全景入口
- [FastStair](../wiki/entities/paper-faststair-humanoid-stair-ascent.md) — 机载高程图 + GPU 并行 DCM 落脚点作训练监督；人形 **高速上楼梯**（LimX Oli ~1.65 m/s）；规划引导 + 分速专家 LoRA 融合
- [Explicit Stair Geometry](../wiki/entities/paper-explicit-stair-geometry-humanoid-locomotion.md) — 与 FastStair 对照：BEV 点云 → 低维几何 token 条件化 PPO，强调 OOD 踢面与 G1 户外长楼梯
- [Capture Point / DCM](../wiki/concepts/capture-point-dcm.md) — FastStair 等规划引导路线的动力学与离散搜索直觉
- [Multi-Expert Distillation（多专家蒸馏）](../wiki/methods/multi-expert-distillation.md) — 分地形/分技能 RL 专家 → DAgger 聚合 → 可选 RLFT；一手资料索引见 sources
- [Parkour in the Wild（IJRR 2026）](../wiki/entities/paper-parkour-in-the-wild.md) — 9 专家 MED + 四深度 LSTM + RLFT；ANYmal D wild 部署；训练代码未开源
- [Robot Parkour Learning](../wiki/entities/paper-robot-parkour-learning.md) — CoRL 2023 五技能 DAgger 蒸馏先例（**已开源**）
- [地形自适应四足最优步态与风格（2026）](../wiki/entities/paper-terrain-adaptive-quadruped-gaits.md) — **步态选择而非技能切换**：CPG+PPO 学 11 种步态，冻结后按能耗/机身稳定/关节平滑度选步态，Go1/Go2 机载深度越障；适合作为本 Stage 的可解释多步态对照
- [Extreme Parkour](../wiki/entities/extreme-parkour.md)
- [TrustLoco](../wiki/entities/paper-trustloco.md) — Go2-W 按深度块可信度做融合；全遮挡可爬台，不能据此盲跳沟。
- [ANYmal Parkour 深读笔记](../wiki/entities/paper-notebook-anymal-parkour-robust-perceptive-locomotion.md)
- [Humanoid Parkour Learning 深读笔记](../wiki/entities/paper-notebook-humanoid-parkour-learning.md)
- [Footstep Planning](../wiki/concepts/footstep-planning.md) — 与 model-based 落脚点方法对照
- [Go2 感知型 OCS2 NMPC：高程图凸分解与落足几何约束](../wiki/entities/ocs2-perceptive-mpc-go2.md) — **模型控制对照路线**：高程图→凸踏面/SDF→NMPC→WBC；注意该 Go2 实现默认关闭足端区域约束，不能据 RViz 绿色区域认定完整楼梯可行
- [PACT](../wiki/entities/paper-pact-humanoid-traversal.md) — 少量示范组合更长接触序列，方向场与规则定时生成全身参考，再蒸馏深度学生；对照固定长度重定向，六栏仿真 98.6%，G1 三类各 5/5。
- [Light-Loco-Parkour](../wiki/entities/paper-light-loco-parkour.md) — 稀疏人体动作种子 Real2Sim2Real 扩成地形族 + 多专家 DAgger/转移 RL/深度 GRU 蒸馏成单一无技能标签深度策略；Lightbot 0 攀爬至 0.83H、踏石 99.9%，Orin Nano 边缘算力 50 Hz；代码未开源
- [ParkourFormer](../wiki/entities/paper-parkourformer.md) — Transformer 用当前状态查询历史，监督未来两步 AMP 状态并条件化动作；G1 九类地形单策略平均穿越 93.85%；去 MSE 下楼塌到 9.50%；代码未开源
- [TRAMP](../wiki/entities/paper-tramp-vision-assisted-bipedal-locomotion.md)（SJTU，IEEE RA-L 2026）— 单阶段视觉辅助 RL：层次特征提取 + MoE actor + 地形相关 AMP，机载低成本深度；真机验证坡/楼梯/高台/宽沟与户外杂乱场景；代码未开源
- [CMoE](../wiki/entities/paper-cmoe.md)（Fudan，ICRA 2026）— 单阶段 PPO + 高程图 MoE，用 SwAV 式地形对比学习解决 vanilla MoE 门控均匀激活；G1 真机 20 cm 台阶、80 cm 沟；官方 Isaac Gym 代码已开源
- [CReF](../wiki/entities/paper-cref.md)（浙大/山大）— 单阶段前向深度 + 本体交叉注意力与 GRU highway 融合，不做 2.5D 建图或几何辅助目标；AgiBot X2 Ultra 零样本楼梯/40 cm 台/80 cm 沟；训练代码未开源
- [SOLE Searching](../wiki/entities/paper-sole-searching.md) — 用仿真落足生成支撑概率图并由机载 LiDAR/深度预测，供统一 G1 步态策略在稀疏支撑地形选落脚点，真机零样本验证
- [Watch Your Step](../wiki/entities/paper-watch-your-step.md)（ETH LEG，arXiv:2610.29612）— 步进前通过 `FootPredictionSupervisor` 在线重训落脚点预测模型并查询高程片区给 PPO 行走策略；G1 `leggedrobotics/foothold-prediction-model` 已开源（含演示权重）

- **动态障碍旁支：** [人形机器人视觉闪避与姿态恢复](../wiki/entities/paper-humanoid-boxing-defense.md) — 比较视觉触发的全身姿态恢复与静态地形选落脚点；不是同一个越障任务。
- [AFP：面向可泛化人形跑酷的对抗力先验](../wiki/entities/paper-afp-humanoid-parkour.md) — 将手辅助翻箱中的接触合力与刚体加速度作为训练期先验补足 AMP，部署时仅凭深度视觉自主切入越障而无需参考轨迹或力传感器

### 推荐做什么
- 复现一个开源 parkour 工作（Extreme Parkour / humanoid parkour）在仿真里的训练
- 对照 **端到端深度策略** 与 **规划引导 RL**（如 FastStair 的 foothold-tracking 预训练）。仅在仿真中逐项去掉各自使用的深度或高程图输入、规划监督、分速专家、地形课程或 waypoint 引导，按地形统计成功率变化。

### 学完输出什么
- 一个能在仿真里过楼梯 + 至少一类离散障碍的感知策略
- 能对一篇新的感知越障论文快速定位它的贡献属于感知、课程还是 reward 设计

---

## Stage 4 系统整合（导航栈 / 真机部署）

### 前置知识
- 带上 Stage 0 的地形分级表、Stage 1 的地形有效范围和 Stage 3 的越障策略。能向[导航栈](depth-navigation.md)报告局部目标不可达并请求重规划。

### 核心问题
- 局部越障策略怎么接上全局导航（waypoint 从哪来、语义目标怎么下发）
- 真机上感知延迟、里程漂移、外参标定误差怎么处理
- 深度数据过期时，哪些路段还能限速盲走？在剩余支撑范围内来得及停稳吗？

### 推荐读什么
- [A3 路径条件控制](../wiki/entities/paper-path-conditioned-humanoid-motion-priors.md) — 单独计本体网络延迟与整机控制节拍。
- [Click-and-Traverse（CAT）](../wiki/entities/cn-os-click-and-traverse.md) — 用局部目标、LiDAR / OctoMap 与全身势场接通 G1 感知越障；对照建图刷新、ONNX 策略周期及部署限制。
- [RoboLINE](../wiki/entities/paper-roboline.md)：从第一视角多模态数据学习与人交互时的导航，把说话者朝向与走到目标拆开，先看仿真评测口径。
- [分层四足导航栈](../wiki/concepts/hierarchical-quadruped-navigation-stack.md)
- [平滑导航路径生成](../wiki/methods/smooth-navigation-path-generation.md)
- [Sim2Real](../wiki/concepts/sim2real.md)
- [Query：locomotion 失效模式](../wiki/queries/locomotion-failure-modes.md)
- [PROOF：OOD 视觉失效时的本体回退](../wiki/entities/paper-proof-loco.md)（CoRL 2026）— 高程图教师随机 mask 学回退、深度 CNN-GRU 学不确定性，以滞回 gate 切断不可靠视觉特征；Go2 + D435 验证。
- [VB-Com](../wiki/entities/paper-notebook-vb-com-learning-vision-blind-composite-humanoid.md)（ICRA 2026）— 把"感知失效"写成可切换的控制问题而不是再加训练噪声：只吃历史本体的回报估计器判断高程图还靠不靠谱，不靠谱就把控制权交给已学会接触恢复的盲策略；G1/H1 双机验证高速迎面行人与零高程输入下的降级恢复；项目页 Code coming soon
- [LoNG：统一学习人形机器人行走、导航与视线](../wiki/entities/paper-long-humanoid-locomotion-navigation-gaze.md) — 在单一策略与单一训练阶段内联合学习人形身体移动与主动视线看路

### 推荐做什么
把 Stage 3 策略接入“目标点 → 路径 → 局部越障”的分层栈。预先规定数据有效期、停稳判据和恢复时限。先在仿真中跑通无故障基线，再在平地和台阶边缘分别注入深度丢帧、延迟和定位漂移。仿真真值仅供核对以下决策，策略只读部署时能获得的观测。

| 失效时的地形与证据 | 预期动作 |
|---|---|
| 已验证的平地或缓坡，定位与支撑区记录仍可信 | 仅在 Stage 0 已验证的速度和载荷范围内允许限速盲走。每步都要确认有效支撑区能覆盖下一步、反应期间的位移、停稳距离和定位误差余量。 |
| 台阶边缘、缝隙、测试失败的路段，或支撑范围不明 | 禁止切入盲走。提前限速，按当前支撑状态受控停稳，暂停推进目标点。等待感知恢复或请求重规划，重新核验落脚区后再走。 |
| 无法在已知支撑区内停稳，或恢复超时 | 触发平台已验证的保护动作并请求接管，记录失败。将余量不足的工况反馈给导航栈，提前减速或绕行。 |

研究练习只在仿真中进行。固定地形、速度和丢帧序列，对比仅按感知置信度切换与同时检查可通行区域的策略，分地形报告跌倒率和误停率。

### 学完输出什么
- **[T3 仿真](motion-control.md#practice-evidence)**　提交平地和台阶边缘的对照轨迹，逐次标记故障、切换、停稳与恢复时刻。统计误入盲走次数、停稳距离和恢复耗时。测试中禁行区不得误切盲走，停步不得越过支撑边界，超时未恢复需单列。
- **T4 整机实测（选做）**　按 [Sim2Real 纵深](depth-sim2real.md) Stage 4 核验标定、时延和保护措施。在受保护的平地区域复测限速、停稳与人工接管，记录设备版本与实测范围。台阶边缘丢帧试验保留在仿真中。

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 盲走基线 | [Terrain Adaptation](../wiki/concepts/terrain-adaptation.md) |
| Stage 1 | 地形表征 | [Terrain Latent Representation](../wiki/concepts/terrain-latent-representation.md) |
| Stage 2 | 感知策略训练 | [Privileged Training](../wiki/concepts/privileged-training.md) |
| Stage 3 | 楼梯 / 跑酷 | [楼梯与障碍感知 locomotion 枢纽](../wiki/tasks/stair-obstacle-perceptive-locomotion.md)；人形高速上楼见 [FastStair](../wiki/entities/paper-faststair-humanoid-stair-ascent.md) |
| Stage 4 | 导航栈整合 | [分层四足导航栈](../wiki/concepts/hierarchical-quadruped-navigation-stack.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [RL 运动控制](depth-rl-locomotion.md) — 盲走基线与训练管线
  - [导航](depth-navigation.md) — 大范围「往哪走」vs 落足「往哪迈」
  - [Loco-Manipulation](depth-loco-manipulation.md) — 越障之后还要操作
  - [Sim2Real](depth-sim2real.md) — 感知策略上真机的域差
  - [模型架构](depth-model-architecture.md) — 横切视角：地形编码器与策略网络的结构选型
- 关联知识页：
  - [楼梯与障碍感知 locomotion 任务枢纽](../wiki/tasks/stair-obstacle-perceptive-locomotion.md)
  - [FastStair](../wiki/entities/paper-faststair-humanoid-stair-ascent.md) — Stage 3 人形高速上楼 · 规划引导 RL
  - [Terrain Adaptation](../wiki/concepts/terrain-adaptation.md)
  - [Terrain Latent Representation](../wiki/concepts/terrain-latent-representation.md)
  - [Privileged Training](../wiki/concepts/privileged-training.md)
  - [Procedural Terrain Generation](../wiki/concepts/procedural-terrain-generation.md)
  - [Capture Point / DCM](../wiki/concepts/capture-point-dcm.md)
  - [Footstep Planning](../wiki/concepts/footstep-planning.md)
  - [Extreme Parkour](../wiki/entities/extreme-parkour.md)

## 参考来源

- [楼梯与障碍感知 locomotion 任务枢纽](../wiki/tasks/stair-obstacle-perceptive-locomotion.md)
- [FastStair](https://arxiv.org/abs/2601.10365)（arXiv:2601.10365）
- [Terrain Adaptation](../wiki/concepts/terrain-adaptation.md)
- [Privileged Training](../wiki/concepts/privileged-training.md)
- [ANYmal Parkour 深读笔记](../wiki/entities/paper-notebook-anymal-parkour-robust-perceptive-locomotion.md)
- Miki et al., *Learning Robust Perceptive Locomotion for Quadrupedal Robots in the Wild* (2022)
- Cheng et al., *Extreme Parkour with Legged Robots* (2023)

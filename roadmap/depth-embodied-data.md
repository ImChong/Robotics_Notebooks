# 具身数据（Embodied Data）

**首屏导读**：

- **为谁**：想把具身数据当成一条可交付工程管线来做的人。
- **路径**：Stage 0–5 · 数据口径与分层 → 采集范式 → 清洗与标注 → 格式与跨具身聚合 → 扩增与合成 → 配比、缩放律与数据飞轮。
- **纵深路线**：[训练数据管线知识链](../wiki/overview/hub-data-pipeline.md)的路线化展开；[模仿学习](depth-imitation-learning.md) / [VLA](depth-vla.md) / [BFM](depth-bfm.md) 纵深共同的上游供给侧。

## 按目标选读

<a id="study-guide"></a>

- **起步**　先读[训练数据管线](../wiki/overview/hub-data-pipeline.md)，拿一条带时间戳的示范追到源轨迹。同一段的裁窗共享观测，不能分到训练和测试两边。
- **任务选读**　在 CPU 上做[来源切分检查](#lab-d34)（T2），先过正常清单，再确认错分的增强样本会被拒绝。记录出错样本、源编号和所属集合。采集质量查 Stage 2，合成数据查 Stage 4。
- **研究复现**　从轨迹计数转到[质量变量分析](../wiki/entities/paper-hidden-variables-real-robot-data-quality-2611-22388.md)。固定任务组成、源轨迹数和训练步数，只换清洗规则，未见场景的成功率仍会提高吗？
- **带回主线**　把冻结的来源分组、派生链和首条泄漏样本交给 [M06](motion-control.md#module-m06)，附各组独立轨迹数。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>数据口径与金字塔分层<br/><em>可扩展性 × 机器人对齐 · 五层</em>"]
  S1["<b>Stage 1</b><br/>采集范式与装置选型<br/><em>遥操作 · 无机器人示教 · ego 视频</em>"]
  S2["<b>Stage 2</b><br/>清洗、质量与标注<br/><em>时序对齐 / 异常过滤 / 自动打标</em>"]
  S3["<b>Stage 3</b><br/>格式与跨具身聚合<br/><em>LeRobot 格式 · OXE schema · 许可</em>"]
  S4["<b>Stage 4</b><br/>扩增与合成<br/><em>重定向 / 仿真 / 生成式 / 人视频</em>"]
  S5["<b>Stage 5</b><br/>配比、缩放律与数据飞轮<br/><em>混合配方 · scaling 读法 · 闭环回流</em>"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5
  Manifest["CPU 单项练习<br/>示例清单"] -. "仅检验切分" .-> S3

  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是"要为一个具身模型（VLA / BFM / WAM / 操作策略）负责数据供给"的人——主战场是采集台账、清洗管线、数据集格式、配比配方与数据飞轮基建，而不是训练算法本身
- 具身数据解决的是 **"策略吃什么"**：它不负责把策略训好（那是 [模仿学习纵深](depth-imitation-learning.md)、[RL 纵深](depth-rl-locomotion.md) 的主题），也不负责证明策略好不好（那是 [具身模型测评纵深](depth-embodied-eval.md) 的主题）；它负责把**物理世界压成可审计、可复用、可缩放的训练资产**
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 本路线是主路线 **L5（学习方法）与 L7（数据/评测基础设施）** 里"训练输入从哪来"环节的展开版；不需要走完 L5 也能单独进入——只要能录下一条带时间戳的观测–动作序列即可起步
- Stage 1 的遥操作采集与 [遥操作纵深](depth-teleoperation.md) 共享同一套硬件与接管口径，区别在于本路线关心的是**采完之后数据还能不能用**；Stage 4 的重定向与 [动作重定向纵深](depth-motion-retargeting.md) 共享映射管线
- 本路线与 [Real2Sim 纵深](depth-real2sim.md) 是**同一供给问题的两条腿**：Real2Sim 造仿真侧资产，本路线管真机与人侧数据的全生命周期，Stage 4 是二者的汇合点

---

## Stage 0 数据口径与金字塔分层：先钉死什么算"具身数据"

**第一课先分清数据能监督哪一层：带时间戳的视频可用于视觉表征或潜动作预训练，但缺本体状态、动作语义和对齐标签时，不能直接当成有动作标注的 BC 轨迹。**

### 前置知识
- 知道有动作监督的策略样本需要观测、动作语义与时间对齐；视频预训练等其他目标所需字段另行定义
- 了解 [模仿学习](../wiki/methods/imitation-learning.md) 与 [行为克隆](../wiki/methods/behavior-cloning.md) 对数据分布的基本要求

### 核心问题
- **具身数据 ≠ 互联网数据**：训练需要速度、姿态、力触、egocentric 视觉、接触滑移等**物理量**，不能像 LLM 那样纯爬文本（见 [人形机器人数据采集产业地图](../wiki/queries/humanoid-robot-data-collection-landscape.md)）
- **五层金字塔与两条轴**：[Data Pyramid](../wiki/entities/paper-data-pyramid-embodied-manipulation.md)（arXiv:2607.24744）以 **可扩展性 × 机器人对齐** 两轴把生态排成真机 / UMI / Ego-Exo / 仿真 / 通用五层——越往上越贵越对齐，越往下越便宜越不对齐，任何配方本质是在这两轴上取点
- **data ≠ 可训练数据**：原始 MoCap / 视频常缺接触与力信息或存在形态差距，需经质量评估与重定向方可入策略（见 [训练数据管线知识链](../wiki/overview/hub-data-pipeline.md)）
- **四轴质量口径**：物理可行性、接触一致性、形态差距、规模与多样性——先有口径才能谈"多少数据够"（见 [Motion Data Quality](../wiki/concepts/motion-data-quality.md)）

### 推荐做什么
- 把手上任意一批采集录像按五层金字塔归位，逐条标出它缺哪些物理量、需要补什么才能进策略
- 给目标任务写一页"数据规格书"：观测键、动作语义、控制频率、成败标签、必须保留的元数据（本体、场景、操作者）

### 推荐读什么
- [具身数据从采集到飞轮（四篇系列地图）](../wiki/overview/embodied-data-collection-to-flywheel-album.md) — 术语→金字塔→飞轮→监督分流的公众号连载枢纽
- [Data Pyramid for Embodied Manipulation](../wiki/entities/paper-data-pyramid-embodied-manipulation.md) — 五层金字塔与三类基础模型的数据配方视角，本阶段的骨架页
- [诺亦腾机器人 · ModalityNet](../wiki/entities/noitom-robotics.md) — 对照全身运动、精细手–物交互和自然场景记录，判断哪些物理量直接采到、哪些要靠模型补全。
- [训练数据管线（知识链汇总）](../wiki/overview/hub-data-pipeline.md) — 原始动作 → 质量评估 → 重定向 → 策略输入的端到端链路
- [Motion Data Quality（动作数据质量维度）](../wiki/concepts/motion-data-quality.md) — 四轴质量口径及其与重定向必要性的因果
- [人形训练数据管线选型指南](../wiki/queries/humanoid-training-data-pipeline.md) — 参考运动来源 / 重定向方案 / 训练范式三层互相约束的决策树

### 学完输出什么
- 一页目标任务的数据规格书（观测键 / 动作语义 / 频率 / 标签 / 元数据）
- 能一句话说清自己要的数据在金字塔哪一层，为此放弃了可扩展性还是对齐度

---

## Stage 1 采集范式与装置选型：谁来产生这些物理量

**采集的成本结构决定整条管线的天花板：同一笔预算，是买遥操作台、发无机器人示教夹爪，还是收第一视角人视频，会把数据量与对齐度拉到完全不同的量级。**

### 前置知识
- Stage 0 内容
- 了解 [遥操作](../wiki/tasks/teleoperation.md) 的基本形态（VR / 外骨骼 / 主从）

### 核心问题
- **六条并行范式**：野外机器人飞轮、VR/外骨骼遥操作、可穿戴无机器人采集、服务换数据、消费品侧传感、标注与场景（地产）层——[人形机器人数据采集产业地图](../wiki/queries/humanoid-robot-data-collection-landscape.md) 给出了每条范式的代表节点与商业结构
- **有机器人 vs 无机器人**：遥操作数据天然与本体对齐但吞吐低；UMI 式手持采集（如 [HandUMI](../wiki/entities/handumi.md)、[BifrostUMI](../wiki/entities/paper-bifrost-umi.md)）脱离机器人采集，吞吐高但要在下游补回本体对齐
- **灵巧采集的传感器选型**：数据手套 vs 视觉遥操作在精度、成本、遮挡鲁棒性、力反馈上各有硬边界（见 [数据手套 vs 视觉遥操作](../wiki/comparisons/data-gloves-vs-vision-teleop.md)）
- **第一视角人视频**：把人变成分布式采集者（[Ego 专题 · 数据采集](../wiki/overview/ego-category-01-data-collection.md)）；[EgoMimic](../wiki/entities/paper-ego-03-egomimic.md) 报告人类数据的缩放效率高于等量机器人数据，但视点与手–爪差异必须在下游对齐
- **质检是稀缺项而非摄像头数量**：采集正在商品化，差异化落在"谁能判断哪些片段可学"（产业地图结论 2）

### 推荐做什么
- 对同一任务分别用遥操作与无机器人示教各采 20 条，记录**单位时间有效样本数**与**下游可用率**，把成本结构算成"每条可用轨迹多少钱/多少分钟"
- 搭一个最小采集台账：每条 episode 记录操作者、场景、本体、失败原因，为 Stage 2 的过滤留下依据

### 推荐读什么
- [Query：人形机器人数据采集产业地图](../wiki/queries/humanoid-robot-data-collection-landscape.md) — 六条范式，提到的项目/论文各有一页；本阶段的全景页
- [操作任务演示数据收集指南](../wiki/queries/demo-data-collection-guide.md) · [灵巧操作数据采集指南](../wiki/queries/dexterous-data-collection-guide.md) — 硬件选型、质量保障与常见陷阱
- [数据手套 vs 视觉遥操作](../wiki/comparisons/data-gloves-vs-vision-teleop.md) — 灵巧采集的选型对照
- [Xbotics 第9讲：操作数据闭环](../wiki/entities/xbotics-handbook-lecture-09.md) — 从 SO-101 遥操作到 LeRobot episode 及回放质检。
- [EgoScale](../wiki/methods/egoscale.md) · [EgoMimic](../wiki/entities/paper-ego-03-egomimic.md) — 第一视角人视频作为可缩放监督源
- [EgoLive](../wiki/entities/paper-ego-02-egolive.md) — 从头戴双目和惯性时间戳追到手部轨迹与子任务指令，分别验收深度误差和语义标注。
- [机器人训练数据市场：2027 展望](../wiki/comparisons/robotics-training-data-market-2027.md) — 从访谈价格、设备证据到试采验收，明确有效小时和闭环收益。
- [机器人数据市场：独立经纪人的观察](../wiki/entities/thedataasset-robotics-data-market.md) — 六类采集信号阶梯、地区供给饱和度、五层供给网络与六步履约验收对照。
- [Panthera-HT 六轴主从遥操平台](../wiki/entities/cn-os-panthera-ht-main.md) — Stage 1 的硬件与 LeRobot 数据采集实例，可观察关节/相机时间对齐与有效样本率
- [HALO：人机对齐的全身移动操作示教](../wiki/entities/paper-halo-2611-16439.md) — Stage 1 直接牵引与自然步行的机器人在环采集：2.3 N 低阻力平台 + 后处理部署对齐；与 UMI 等无机器人示教的动作映射成本对照
- [YMate RoboGene：FZMotion 多模态数据采集系统](../wiki/entities/ymate-robogene-data-collection.md) — 商用多工位同步采集与清洗验收入库；动作重定向及仿真策略训练属于配套 RoboMaster，公开网页未给可运行源码
- [Figure 穿戴式示教数据采集申请](../wiki/entities/patent-figure-portable-data-collection-us20260364774a1.md) — 用一套穿戴接口支持无机器人记录和在环遥操，分别记录原始人动作、映射目标和真机反馈。
- [Nimo Robotics N1 Glove / D1 Hand](../wiki/entities/nimo-robotics-contact-intelligence.md) — 匹配运动学的专家示教与视觉/触觉/声音接触操作数据思路；数据采样率与开放性尚待官方原文证实。
- [ITW-Ego Plus：真实场景按需采集模态](../wiki/entities/itw-ego-plus.md) — Sol 第一视角配 Body/Wrist/Exo/Touch/Sound 选配，按遮挡、全身运动和接触监督缺口选型；未公布完整 schema / 许可，勿把 HiPHI 规模当作 Plus 规模
- [GenRobot DAS 2.0](../wiki/entities/genrobot-das-2-0.md) — 按任务选择头戴视觉、腕部近景和手部触觉；先核对设备代际与实际输出字段，不把新硬件规格套到旧版 [Gen-HumanEgo](../wiki/entities/gen-human-ego-dataset.md) 公开 MCAP 数据
- [HandUMI](../wiki/entities/handumi.md) · [BifrostUMI](../wiki/entities/paper-bifrost-umi.md) — 无机器人示教接口的夹爪侧与人形全身侧两种形态
- [ACE-Data-0](../wiki/entities/paper-ace-data-0.md) — 把真实家居做成时空校准录制工作室（150 h / 17M 帧 / 75k episodes）的场景化采集样本
- [HumanCOIN：注视/肌电/脑电分层采集](../wiki/entities/paper-humancoin-human-intent-egocentric-manipulation.md) — L1 10,000 h 估计注视、L2 2,000 h 实测肌电、L3 500 h 实测脑电；按真实模态覆盖选择采集与建模方案。
- [VBot Exo2Ego Policy](../wiki/entities/paper-vbot-exo2ego-policy.md) — 双 iPhone EGO/EXO 配对 RGB-D + 单视角众包采集，区分真实视角与生成视角；尚非带机器人动作真值的示教数据
- [ACT-1（Sunday Robotics）](../wiki/entities/sunday-robotics-act1.md) · [周日机器人（Sunday Robotics）](../wiki/entities/sunday-robotics.md) — 与 Memo 三指手 1:1 共设计的 Skill Capture Glove + Skill Transform（自报 90% 转化率）及 US Memory Developers 48h 居家采数闭环，全栈闭源对照样本
- [HubEgo-100K：真实作业第一视角视频与惯性数据](../wiki/entities/hubego-100k.md) — 真实作业场所与家庭中的人类第一视角视频 + 同步 IMU，带语言与步骤标注及 LeRobot/MCAP 载体（不含机器人关节动作真值）
- [BAAI VTLA Dataset（北邮–智源视触语言动作数据）](../wiki/entities/baai-vtla-dataset.md) — 配视觉触觉相机的天机 Syndexy 板卡装配与插销入孔抽样示范数据
- [EgoMyo](../wiki/entities/paper-egomyo.md)（清华等）— 裸手第一视角 RGB + 18 通道腕部 sEMG + 注册到 MANO 网格的接触与法向力基准（50 被试、5.75M 帧、两次佩戴；代码与数据已开源，限桌面平面按压）
- [Fiber Optic Sensing Glove](../wiki/entities/paper-fiber-optic-sensing-glove.md)（Meta / Shirley Ryan）— 多芯 FBG 形状传感手套抗视觉遮挡采集 22-DoF 全手姿态（实测 20 相机动捕在操纵阶段仍有 34% 帧被遮挡；未公开代码）

### 学完输出什么
- 一张"范式 × 单位可用轨迹成本 × 对齐度"的选型表
- 一套带元数据的采集台账模板，能追溯任意一条轨迹的来源与失败原因

---

## Stage 2 清洗、质量与标注：把脏数据变成专家轨迹

- [EgoHOIR](../wiki/entities/paper-egohoir.md) — 第一视角视频数据质量：固定522段母集，联合几何门控、手物关系误差、覆盖率和处理吞吐；不把通过门控等同于物理可执行。

**采集端的每一个毫秒抖动、每一次犹豫、每一处重定向穿模，都会在训练时变成策略的分布熵——清洗不是可选项，是模仿学习不学偏的前提。**

### 前置知识
- Stage 1 内容
- 会写基本的时序重采样与插值，了解关节限位/速度限幅等物理校验

### 核心问题
- **时序对齐**：分别记录传感器采样、命令发送与实际执行时间，实测时钟偏差及链路延迟，再重采样到目标控制频率；NTP/PTP 或硬件触发只解决相应时钟/采样同步，不能自动消除传输与执行延迟（见 [具身数据清洗](../wiki/concepts/embodied-data-cleaning.md)）
- **异常轨迹过滤三件套**：物理校验（关节限位 / 角速度 / 瞬时接触力）、任务成败判定、平滑度检查（二阶导突变）
- **重定向误差修复**：人手与灵巧手拓扑不同，映射后需小型 IK 微调消除"隔空移物"；[HumanNet](../wiki/entities/humannet.md) 给出的 robot-ready 判据是**重定向误差 < 15 mm、有效帧覆盖率 > 60%**
- **分段与剪辑**：剔除首尾静止期，只留对任务有实质贡献的交互片段，提高信息密度
- **自动标注**：用 VLM 为海量原始轨迹生成文本描述与成功率标签，是把清洗从人力密集变成可缩放的关键（见 [Auto-labeling Pipelines](../wiki/methods/auto-labeling-pipelines.md)）
- **失败数据不是垃圾**：成败标签本身是监督信号，[Data Pyramid](../wiki/entities/paper-data-pyramid-embodied-manipulation.md) 把"失败恢复"列为六大开放挑战之一——一刀切只留成功轨迹会丢掉恢复能力

### 推荐做什么
- 对一批原始 episode 跑一遍"对齐 → 物理校验 → 成败判定 → 剪辑"四步，统计每一步的淘汰率，找出真正的产能瓶颈
- 用一个 VLM 给同一批轨迹自动打标，人工抽检 50 条算准确率，判断自动标注能否替代人工质检

### 推荐读什么

- [ESpaDa](../wiki/entities/espada.md) — 第一视角单帧生成空间标注，再由独立模型审校；不直接提供动作标签。

- [ARISE](../wiki/entities/paper-arise.md) — 用 AR 在执行前预览并修正策略动作，形成干预数据。
- [Embodied Data Cleaning（具身数据清洗）](../wiki/concepts/embodied-data-cleaning.md) — 时序对齐 / 异常过滤 / 重定向修复 / 分段剪辑四步管线，本阶段的核心页
- [Maxinsights：第一人称数据质检案例](../wiki/entities/maxinsights-physical-ai-data.md#工程实践与开放状态) — 按质检结果分流后处理重跑与现场补采，对照相机轨迹误差和位姿输出覆盖率。
- [Motion Data Quality](../wiki/concepts/motion-data-quality.md) — 用四轴口径给清洗结果打分
- [Auto-labeling Pipelines](../wiki/methods/auto-labeling-pipelines.md) — VLM 自动生成描述与成功率标签
- [灵巧操作数据管线与 RL 训练基建指南](../wiki/queries/dexterous-manipulation-data-pipeline.md) — 清洗产物如何接上训练基建
- [Other hand：LeRobot 相机语义审计](../wiki/entities/other-hand.md) — 对比关节独立活动与腕部图像变化；区分双臂互换、缺少腕相机与拒答。
- [Anneal：第一视角视频联合标注](../wiki/entities/dexgem-anneal.md) — Stage 2 对照相机与世界坐标的手部误差及子任务时间轴，分开审计原始输出和额外几何优化。
- [AgiBot 真机数据质量隐藏变量（arXiv:2611.22388）](../wiki/entities/paper-hidden-variables-real-robot-data-quality-2611-22388.md) — Stage 2 质检前置：以真实遥操作与 π₀.₅ 真机对照检查决策可见性、关节零位对齐、冗余路程和轨迹连续性；避免只按成功率收录。
- [FOCUS：按动作可观测性筛选示范](../wiki/entities/paper-focus-observability.md) — 用额外相机视角或历史帧检查部署输入是否漏掉关键线索。辅助观测用于离线筛选，部署策略沿用原输入。
- [SPL Hockey Goalie 3D](../wiki/entities/spl-hockey-goalie-3d.md) — 单守门员 81 次射门的 19 点人体–冰球三维时序样本；比较 60 Hz 最近邻配对、缺测 null 与轨迹平滑的真实数据质量边界
- [Data Pyramid：DataPyramid LeRobot v3 质量清洗](../wiki/entities/paper-data-pyramid-embodied-manipulation.md) — 六类数据转为统一格式并按帧标注 `quality.valid` 的官方开源案例；区分处理清单、可下载范围与质量版本
- [HumanNet](../wiki/entities/humannet.md) — 采集 → 处理 → 标注三阶段大规模管线，含 robot-ready 子集的量化判据
- [TacClaw-Infinity（视触觉语言动作数据集）](../wiki/entities/paper-tacclaw-infinity.md) — Stage 2 案例：以触觉接触事件支撑分段与空间标注，结合可达性/可操纵度做跨本体筛选；采集规模与公开子集须分开核验
- [FACET：机器人数据筛选与多模态标注工具包](../wiki/entities/facet.md) — 将数据筛选（DFP）与多模态标注（DAP）解耦为共享原索引的独立管线
- [VAGA：机器人视频动作边界与子任务自动标注](../wiki/entities/paper-vaga.md) — 先检测夹爪等运动变化边界，再由 VLM 基于关键帧聚合动作事件与子任务指令
- [成功的错觉：为什么有效示范会破坏视觉运动策略](../wiki/entities/paper-illusion-of-success.md) — 揭示终局成功不等于闭环观测可靠：连续停顿与大幅换视角会直接污染策略训练数据

### 学完输出什么
- 一条可复跑的清洗脚本 + 每步淘汰率报表
- 一份自动标注 vs 人工质检的准确率对照，能说清哪些标签必须留人

---

## Stage 3 格式、数据集与跨具身聚合：让数据能被别人（和明天的自己）读懂

**格式决定复用半径。同一批轨迹，写成自定义 pickle 只有自己能训，写成通用 schema 就能进联合训练、进公开榜、进别人的消融。**

### 前置知识
- 整理自己的数据集时，带上 Stage 2 的质量与标注记录。只跑来源检查时，使用下方脚本生成的示例清单即可。
- 了解一个开源训练框架的数据接口（如 LeRobot dataset）

### 核心问题
- **统一的是 schema，不是动力学**：[Open X-Embodiment](../wiki/concepts/open-x-embodiment.md)（[arXiv:2310.08864](https://arxiv.org/abs/2310.08864)）把 **60+ 数据集、22 类本体、超过 100 万条轨迹** 整理到相对统一的格式，价值先在数据基础设施、然后才在 RT-X 模型；但统一只发生在存储 schema 与常见末端动作层，**并没有消除本体差异**（见 [OXE 详情页](../wiki/entities/paper-open-x-embodiment.md)）
- **元数据必须随轨迹走**：每个 episode 要保留本体、数据源、任务文本、观测键、动作语义与时间结构，否则统一张量会掩盖不可比数据
- **正迁移不是必然**：RT-X 实际只选了 9 种本体入同一模型，结论支持"数据多样性帮助迁移"，不支持"训一次就能零样本控任意机器人"
- **工具链与格式生态**：[LeRobot](../wiki/entities/lerobot.md) 把采集、训练、仿真评测与部署收进同一套数据抽象，是当前最省事的落地格式选择之一
- **厂商模型的数据供给例子**：[KUAVO-VLA-1.0](../wiki/entities/kuavo-vla-1.md) 声称使用 600+ 小时 Kuavo 真机数据开展二次训练；其配套数据目前需申请审核，截图数字和许可边界见实体页。
- **数据集选型与许可**：参考运动与操作数据集在规模、模态、许可上差异巨大（[数据集选型对照](../wiki/comparisons/humanoid-reference-motion-datasets.md)）；[NVIDIA Physical AI 数据集](../wiki/entities/nvidia-physical-ai-datasets.md) 等集合存在**部分子集门控**，选型时须先核查可商用边界

<a id="lab-d34"></a>

### 在扩增前冻结源轨迹清单

从 [M00](motion-control.md#module-m00) 的数据版本和 [M06](motion-control.md#module-m06) 的切分记录开始。先给每条原始采集分配全局唯一的 `source_id`，再按源轨迹分配 `train`、`val`、`test`。裁窗、改视角、翻转和再次增强都继承最初来源与集合。接管与人工修正区间沿用[遥操作标注](depth-teleoperation.md#lab-d02)，不能因裁窗而丢失。

| 字段 | 约定 |
|---|---|
| `sample_id`、`parent_id` | 样本唯一编号与直接父样本。源行的父编号留空 |
| `source_id`、`split` | 源行的样本编号与冻结的集合。所有后代必须一致 |
| `scene_id`、`object_id` | 原始场景与物体分组。若评测承诺未见场景或物体，分别启用组间隔离 |

**T2 检查。** 在仓库根目录用 Python 3.10+ 运行[切分检查器](../examples/roadmap/splits.py)。第一条命令先把三条源轨迹的集合写入 `frozen.json`，再各生成两个带扰动的副本（位置序列见 `positions_m.json`），另写一份故意错放的清单。第二条检查合法清单，第三条应报告错放的样本和源编号并以非零状态退出。

```bash
python3 examples/roadmap/splits.py --demo runs/roadmap/splits
python3 examples/roadmap/splits.py runs/roadmap/splits/manifest.csv --frozen runs/roadmap/splits/frozen.json --isolate scene_id object_id
python3 examples/roadmap/splits.py runs/roadmap/splits/leak.csv
```

真实数据使用相同列名。把扩增前的 `source_id → split` 映射另存为只读 JSON 对象并用 `--frozen` 指定，即使整个来源连同所有后代同时换组也能拦截。省略该选项只能检查当前清单的内部一致性。检查器核查清单中的父子关系和源编号，不会从像素推断未登记的副本。多源拼接应先把共同来源归为同一组再切分。动作单位、控制模式和归一化统计另写入版本化说明，交给 [VLA 首次微调](depth-vla.md#lab-d32) 和 [M10](motion-control.md#module-m10)。

### 推荐做什么
- 把自己一批数据导出成 LeRobot 兼容格式，跑通"别人 clone 下来能直接训"的最小闭环
- 挑 3 个公开数据集（如 [AMASS](../wiki/entities/amass.md)、[AgiBot World 2026](../wiki/entities/agibot-world-2026.md)、[Humanoid Everyday](../wiki/entities/humanoid-everyday-dataset.md)），逐条核对模态、许可与本体元数据是否齐备

### 推荐读什么

- [Open Agentic Robotics](../wiki/entities/dataset-open-agentic-robotics.md)：14源 Agent 轨迹、JSONL/TAR 配对与真实 actor 上下文边界和训练资格。

- [BridgeData V2](../wiki/entities/painode-085-bridgedatav2.md) 和 [DROID](../wiki/entities/paper-rcl-ref-aa9c28fbf4242ea03696-droid-a-large-scale-in-the-wild-robot-manipulati.md) — 对比低成本同构数据的技能多样性与分布式采集的场景多样性，分别核对5Hz、15Hz及RLDS格式。
- [Open X-Embodiment](../wiki/concepts/open-x-embodiment.md) 与 [OXE / RT-X 详情页](../wiki/entities/paper-open-x-embodiment.md) — 跨具身聚合的边界与正迁移证据链
- [Open X-Simulation](../wiki/entities/oxs-trajectory-collaboration.md) — 跨实验室仿真轨迹的统一规范仍在共建；与 OXE 的已发布真机数据分开看。
- [LeRobot（Hugging Face）](../wiki/entities/lerobot.md) — 串起采集、训练、评测和部署。固定接口版本时，按 [v3 格式文档](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)核对 episode 元数据，并分别记录策略和电机周期。
- [机器人操作数据集与基准选型](../wiki/comparisons/robot-manipulation-data-benchmark-selection.md) — 分开比较训练数据与评测套件，并核对观测、动作接口和许可，补足下列人体参考动作数据的另一类用途
- [人形参考运动与操作数据集选型](../wiki/comparisons/humanoid-reference-motion-datasets.md) — AMASS / LAFAN1 / OMOMO / PHUMA / Humanoid Everyday 的对照
- [HiPHI](../wiki/entities/paper-hiphi.md) — Frame–LU 设计采集覆盖；617.5 h 发布量含镜像增强；研究同步 HOI 与数据扩展时关注原始时长、单位、split 和许可
- [HiPHI-Hand](../wiki/entities/dataset-hiphi-hand.md) — 双鱼眼视频与逐帧双手 3D 真值；适合手姿态重建与标定质检，不是可直接执行的机器人示教。
- [DexHOI](../wiki/entities/paper-dexhoi.md) — 高速同步多视角手物数据；区分 RGB 帧计数、模型估计的几何标签、实际发布范围与 CC BY-NC 许可。
- [OpenLET LET-HumanMotion-Roban2](../wiki/entities/openlet-humanmotion-roban2.md) — 乐聚 Roban 2.2 小脑全身动作集：五类动作重定向到鲁班、120 fps 重采样，申请制；用于运控模仿训练
- [AgiBot World 2026](../wiki/entities/agibot-world-2026.md) · [NVIDIA Physical AI 数据集](../wiki/entities/nvidia-physical-ai-datasets.md) — 真机操作与官方合集两类公开数据源，注意门控与许可
- [das-datakit](../wiki/entities/cn-os-das-datakit.md) · [DataEval](../wiki/entities/cn-os-dataeval.md) — MCAP 解析/转换与数据集评测的开源工具侧
- [HABIT：双臂操作人机交互示范数据集](../wiki/entities/paper-habit-human-aware-manipulation.md) — 同场合作、并行作业与手势指引的双臂人机协调示范数据集
- [WebDataset](../wiki/entities/webdataset.md) · [NVIDIA DALI](../wiki/entities/nvidia-dali.md) — 大规模具身多模态训练数据的 TAR 分片流式读取与 CPU/GPU 异步解码预处理底座

- [BrainCo CoMaR RevoHuman](../wiki/entities/dataset-brainco-comar-revohuman.md) · [BrainCo Teleop RevoTron](../wiki/entities/dataset-brainco-teleop-revotron.md) — MCAP 人手实测触觉与双臂机器人动作分层，核对多频时钟、索引快照及不同许可。

### 学完输出什么
- 数据格式说明（字段、单位、采样时钟、来源与许可）、冻结清单、自动检查结果和一次泄漏反例。
- 能说清跨具身聚合在自己场景下**能借到什么、借不到什么**

---

## Stage 4 扩增与合成：用便宜的数据换贵的数据

**真机轨迹是金字塔顶端最贵的一层。这一阶段的全部工作，是用重定向、仿真、生成与人视频把便宜层的数据"折算"成对齐层的有效样本。**

### 前置知识
- Stage 3 内容
- 了解 [动作重定向](../wiki/concepts/motion-retargeting.md) 与 [Sim2Real](../wiki/concepts/sim2real.md) 的基本概念

### 核心问题
- **重定向：人 → 本体**：把人体动捕/视频映射到机器人骨架，是把 Ego-Exo 层折算到真机层的主路径；物理可靠性需专门数据集与流程保障（如 [PHUMA](../wiki/entities/dataset-bfm-phuma.md)），细节见 [动作重定向纵深](depth-motion-retargeting.md)
- **仿真与 Real2Sim：场景 → 可训练环境**：仿真数据易于缩放但多样性受限于物理引擎建模能力；把真实场景压成可训练资产的做法见 [Real2Sim 纵深](depth-real2sim.md) 与 [SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md)
- **生成式增强：长尾 → 样本**：用扩散/视频编辑针对性合成长尾失败与罕见交互，低成本扩充演示库（见 [Generative Data Augmentation](../wiki/methods/generative-data-augmentation.md)）
- **人视频置换 teleop（可量化）**：[Perceptron Isaac 0.5](../wiki/entities/perceptron-isaac-05.md) 在固定 80:30:30 通用:ego:UMI 混合下报告——通用视频从 1k h 升到 1M h，达到同一 held-out 动作损失所需的 teleop 从约 **5.9k h 降到 28 h（约 210×）**；这是目前少数给出"置换等高线"而非单点结论的开源对照
- **扩增的失真边界**：合成数据同样要过 Stage 2 的清洗口径，否则只是把 gap 从采集端搬到了训练集里

### 推荐做什么

**先查泄漏。** 每次扩增后重新运行 [Stage 3 检查器](#lab-d34)。以源轨迹为单位报告各集合数量和交集，任何交集非空都应在训练前拦截。验证和测试的副本只用于相应集合的鲁棒性评测。按[具身测评](depth-embodied-eval.md#lab-d27)合并同源结果，不能把增强副本当作独立样本。

**研究对照**　固定训练预算，用独立仿真场景作外部参照。把按样本随机切分作为专门的泄漏反例，与按源轨迹分组比较，报告两种内部成功率各自偏离外部结果多少。

- 为同一任务准备三份等预算数据（纯真机 / 真机+仿真 / 真机+人视频），在同一策略上比下游成功率，量出自己场景的"折算率"
- 挑一类长尾失败（滑脱、遮挡、错抓），用生成式增强补 200 条，验证补的是不是模型真正缺的分布

### 推荐读什么

- [AnyR2V](../wiki/entities/paper-anyr2v.md) 与 [R2V-LiDARGen](../wiki/entities/paper-r2v-lidargen.md) — 从路侧多帧观测生成目标车辆的相机视频或点云；按源场景留出，区分视频/点云生成指标与真实检测的下游增益。

- [Imitative Autonomous Play](../wiki/entities/paper-imitative-autonomous-play.md) — 从小规模遥操 play 训练自动采集策略，再用真实交互训练动力学模型。
- [ESEnv-2k：房间级文本生成仿真环境](../wiki/entities/dataset-esenv-2k.md) — 用同类型场景的不同 USDZ 变体检查布局与资产泛化；首批场景包不等于带动作标签的训练轨迹。
- [训练数据从哪里来](../wiki/concepts/training-data-supervision-across-stack.md) — 语言模型数据工程的对照阅读：将候选生成、独立验收与留出评估分离；实验配方不直接迁移到机器人。
- [Ego2Wrist](../wiki/entities/paper-ego2wrist.md) — 头戴视频到双腕视频与 HCC 筛选：验证合成视觉增量，同时保留真实数据流；尚无下游策略结果。
- [BONES PRISM](../wiki/entities/bones-prism.md) — 保留同一段 RP02 动作，换灯光、场景与机位；分别核对视觉覆盖度和独立动作覆盖度。
- [DemoFoundry](../wiki/entities/paper-demofoundry-photorealistic-robot-data.md) — 以物理仿真提供动作监督，再用生成渲染补外观；对照仅仿真示范的训练效果。
- [TouchTwin：真实触觉约束的数据增广](../wiki/entities/paper-touchtwin-2611-17619.md)：同步真实触觉与 MuJoCo 物理回放，扩充有力标签的示范。
- [Dex-X Force：力标签仿真抓举轨迹](../wiki/entities/dataset-dexx-force.md) — 仿真策略生成五指三维接触力；区分目标物体与桌面接触，并按父参考和物体划分数据。
- [RoboTryOn：人类视频合成带动作标签的灵巧机器人示范](../wiki/entities/paper-robotryon.md) — Stage 4 人视频→机器人数据的生成式路线；重点验收视频真实性、IDM 动作回放、腕部 IK 与数据成本（训练仍需本体机器人数据）。
- [Generative Data Augmentation](../wiki/methods/generative-data-augmentation.md) — 长尾与罕见物理交互的低成本合成
- [Physicl Scenes：人工场景与移动取放](../wiki/entities/paper-physicl-scenes.md) — 从度量资产、碰撞与部件标注生成闭环专家示范；区分场景数量和动作覆盖，数据发布状态以官方页为准。
- [Spatial Foundry：空间智能多模态数据集](../wiki/entities/paper-spatial-foundry.md) — 以可编辑住宅场景控制相机路径和对象状态，提供对齐的 RGB-D、几何与视频监督；完整数据须核实访问许可，不当作机器人动作演示。
- [VBot Exo2Ego Policy](../wiki/entities/paper-vbot-exo2ego-policy.md) — 第三人称操作视频经 MiniMax-H3/LoRA 生成第一视角 RGB；训练期几何退火与手–物监督，推理无需目标相机标定；使用前须验证合成接触/动作的真实性
- [ARSTAG](../wiki/entities/paper-arstag.md) — 单图与任务指令经场景重建、专家生成和扩增产出仿真示范，归合成数据支路，不当作实机采集装置
- [Perceptron Isaac 0.5](../wiki/entities/perceptron-isaac-05.md) — 通用视频置换 teleop 的开源等高线，本阶段最可操作的量化锚点
- [EgoScale](../wiki/methods/egoscale.md) — 人视频预训练 + 小规模视点对齐 mid-training 的两段式配方
- [Real2Sim 纵深](depth-real2sim.md) 与 [SimFoundry](../wiki/entities/paper-simfoundry-real2sim-scene-generation.md) — 仿真侧资产供给的姊妹路线
- [Movens-Zero / Movens-5M](../wiki/entities/paper-movens-zero.md) — Stage 4 视频→机器人动作的规模化数据实例：15M 人类序列经修复、G1 重定向、闭环跟踪筛选为论文报告的 5M 可执行轨迹；分清 HF 预览与全量 tar shards 及 `other` 许可
- [PHUMA](../wiki/entities/dataset-bfm-phuma.md) 与 [动作重定向纵深](depth-motion-retargeting.md) — 人 → 本体折算的物理可靠性侧
- [BeyondRetarget Plus（单目人体视频 → 多机运动数据）](../wiki/entities/paper-beyondretarget-monocular-humanoid.md) — 读详情页的 Plus 扩展一节。离线转换使用移动相机、世界轨迹与 C-RC1，评估时还要统计失败片段并核对许可证。
- [SoftMimicGen](../wiki/entities/paper-softmimicgen.md) — 少量遥操作示范 + 子任务标注 + 自动轨迹生成，批量合成毛巾 / 绳索 / 毛绒玩具等可变形物体操作数据（ICRA 2026）
- [Agentic Data Curation](../wiki/entities/paper-agentic-data-curation.md) — 编码智能体追踪学生 rollout 失败并反查特权 GaP 教师节点，迭代修订演示生成程序与配比（`XinyueZhuXY/agentic-data-curation` 已开源）
- [SimScale](../wiki/entities/paper-simscale-agentic.md) — 类别级资产生成器 + 单条仿真示范扩展多几何、多姿态双臂训练数据并迁真机（`ARISE-Initiative/simscale` 已开源）
- [RoboHome](../wiki/entities/paper-robohome.md) — 真实户型约束全屋生成 + 回滚重放验证移动操作轨迹（`Roboparty/RoboHome` 公开场景流水线，轨迹生成与评测脚本分开）
- [JoyAI-Sim：具身数据金字塔的仿真双向转换工具链](../wiki/entities/paper-joyai-sim.md) — 经校准仿真双向打通真机数字孪生、第一人称人类演示约束转换与策略评测（初稿旧名 DataLadder）
- [Casual Exo2Ego：从移动第三人称相机生成第一视角](../wiki/entities/paper-casual-exo2ego.md) — 从单目第三人称视频恢复场景、人体与头部相机轨迹并条件渲染第一视角视频
- [ReEmbody：零样本数据迁移实现跨本体学习](../wiki/entities/paper-reembody.md) — 保留源示范任务关系并重解目标机器人动作，经物理验收后同步渲染目标观测用于策略微调
- [VideoManip：从单段 RGB 人类视频重建 3D 手–物轨迹](../wiki/entities/paper-videomanip.md) — 无穿戴零机器人示范，结合 ContactOpt 接触优化、GeoCalib 重力对齐与 DemoGen 单轨迹几何扩增训练真机 LEAP Hand（arXiv:2602.09013；仅重建管线已开源）
- [DexImit：单目人类视频生成双手灵巧操作数据](../wiki/entities/paper-deximit.md) — 近度量 4D 重建 + Action-Centric 双手调度 + BODex 力闭合与 cuRobo 规划，兼容 Veo3/Wan2.2 生成视频并验证缩放复用源抓取（RSS 2026；开源 15 阶段数据生成管线）

### 学完输出什么
- 一张自己场景的"便宜数据 → 有效真机样本"折算率表
- 能说清哪些能力可以用合成数据补、哪些必须真机采

---

## Stage 5 配比、缩放律与数据飞轮：从"攒数据"到"数据会自己长"

- [FAR-1 Manipulation](../wiki/entities/amazon-far-1-manipulation.md)：两轮规模预训练之间做中训练单变量消融，并用实物闭环评测决定保留项。

### 前置知识
- Stage 0–4 内容
- 了解 [具身规模法则](../wiki/concepts/embodied-scaling-laws.md) 的基本读法

**方向 A：混合配比是配方问题，不是加总问题**
- [Hi-H2H](../wiki/entities/paper-hi-h2h.md) — 人类动作中训练固定任务预算比较视觉与运动对齐，避免只按采集小时数判断价值。
- [机器人策略到底需要多少数据？（Voxel51 综述）](../wiki/overview/voxel51-robot-policy-training-data.md) — 把数据预算拆解为场景覆盖、关键动作质量、失败恢复与留出闭环收益，而非用总小时数预测成功率
- 五层金字塔的取点即配方：[Data Pyramid](../wiki/entities/paper-data-pyramid-embodied-manipulation.md) 从数据配方视角分析具身脑 / VLA / WAM 三类基础模型，说明同一批数据对不同模型族的价值并不相同
- [京东 JoyAI 具身智能团队](../wiki/entities/joyai.md) — 按采集、仿真筛选、策略训练对照同一团队的报告，区分数据集发布规模和模型实际使用的训练规模。
- 跨形态混合训练常优于单一形态，且**多样性往往比单任务高精度更重要**（[Embodied Scaling Laws](../wiki/concepts/embodied-scaling-laws.md) 核心观察 1–2）；但混合比例本身是超参，需要自己的消融

**方向 B：缩放曲线怎么读（也怎么被误读）**
- **开源可对照**：[EgoScale](../wiki/methods/egoscale.md) 在 1k–20k h egocentric 轨迹上报告验证损失与数据规模近 log-linear，并与真机灵巧后训练表现强相关
- [SHAPE](../wiki/entities/paper-shape-egocentric-dexterous-manipulation.md) — 2,811 小时人类数据与 228 小时遥操作按 1:1 采样；用匹配消融区分数据配比、动作监督和部署读出。
- **闭源自报需降权**：[Dyna-2](../wiki/entities/dyna-2.md)（1k–1M h 人→机）、[GEN-1.5](../wiki/entities/generalist-gen15-one-shot.md)、[Skild S1](../wiki/entities/skild-s1.md)（1k→100k h；未见任务 ICL 66% vs 语言 9%）指标域与协议各不相同，**宜对照读而非合并曲线**
- **参数缩放不能替代具身监督**：[RynnBrain 1.1](../wiki/entities/paper-rynnbrain-1-1.md) 在统一配方下显示推理密集型认知上 matched Qwen3.5 出现负缩放、定位上最大 Qwen 仍低于最小 RynnBrain——显式空间/具身监督与参数缩放是互补关系

**方向 C：数据飞轮与评测回流**
- 飞轮 = "采集–清洗–训练–部署"自动化闭环，靠 Scaling Law 让覆盖与性能自我强化（见 [Data Flywheel](../wiki/concepts/data-flywheel.md)）
- 野外闭环的学术锚点是 [RPDF / Scanford](../wiki/entities/paper-scanford-robot-powered-data-flywheel.md)：机器人边干活边用任务结构自动标注，闭环微调
- 飞轮的刹车是评测：没有可信的验收口径，回流数据只会放大既有偏差——评测侧见 [具身模型测评纵深](depth-embodied-eval.md) 与 [具身评测基准知识链](../wiki/overview/hub-embodied-eval-benchmark.md)

**方向 D：与整机栈汇合**
- 本路线的产物直接决定 [VLA 纵深](depth-vla.md)、[BFM 纵深](depth-bfm.md)、[WAM 纵深](depth-wam.md) 的上限；数据侧的每一个口径缺失，最终都会以"策略在真机上莫名其妙失败"的形式暴露
- 产业侧的场景所有权与标注层（自建工厂 vs 现有物业、人类质检供应商）正在成为隐形基建，选型时值得纳入（见 [人形机器人数据采集产业地图](../wiki/queries/humanoid-robot-data-collection-landscape.md)）

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 数据口径与金字塔分层 | [Data Pyramid for Embodied Manipulation](../wiki/entities/paper-data-pyramid-embodied-manipulation.md) |
| Stage 1 | 采集范式与装置选型 | [人形机器人数据采集产业地图](../wiki/queries/humanoid-robot-data-collection-landscape.md) |
| Stage 2 | 清洗、质量与标注 | [具身数据清洗](../wiki/concepts/embodied-data-cleaning.md) |
| Stage 3 | 格式与跨具身聚合 | [Open X-Embodiment](../wiki/concepts/open-x-embodiment.md) · [RoboFlywheel](../wiki/entities/roboflywheel.md)（LeRobot V2.1 统一目录 + Recipe） |
| Stage 4 | 扩增与合成 | [Generative Data Augmentation](../wiki/methods/generative-data-augmentation.md) |
| Stage 5 | 配比、缩放律与飞轮 | [Embodied Scaling Laws](../wiki/concepts/embodied-scaling-laws.md) · [Data Flywheel](../wiki/concepts/data-flywheel.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)（本路线是 L5/L7 训练输入与数据基础设施环节的展开版）
- 知识链汇总页：[训练数据管线（知识链汇总）](../wiki/overview/hub-data-pipeline.md) — 本路线的 wiki 侧枢纽
- 姊妹路线：[Real2Sim（真实世界 → 可仿真资产/场景/孪生）](depth-real2sim.md) — 仿真侧资产供给，与本路线在 Stage 4 汇合
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [遥操作](depth-teleoperation.md) — Stage 1 采集装置的硬件侧
  - [模仿学习](depth-imitation-learning.md) — 本路线产物的第一消费者
  - [动作重定向](depth-motion-retargeting.md) — 人 → 本体折算的方法侧
  - [VLA](depth-vla.md) — 大规模跨具身数据的主要训练出口
  - [具身测评](depth-embodied-eval.md) — 飞轮的验收侧
  - [模型架构](depth-model-architecture.md) — 数据供给撑住的容量上限最终落在结构选型上
  - [跨具身迁移](depth-cross-embodiment.md) — Stage 3 多本体数据聚合、重加权与配比的直接上游
  - [RSI（递归自我改进）](depth-rsi.md) — 数据飞轮向元层面策略与采集管线自迭代扩展

## 参考来源

- [Data Pyramid for Embodied Manipulation](../wiki/entities/paper-data-pyramid-embodied-manipulation.md) 与 [Data Pyramid for Embodied Manipulation](https://arxiv.org/abs/2607.24744)
- [Query：人形机器人数据采集产业地图](../wiki/queries/humanoid-robot-data-collection-landscape.md) 与 [Humanoid Robot Data: Collection Methods and Investment Opportunities](https://leoinai.substack.com/p/invest-humanoid-robot-datacollection)
- [具身数据清洗](../wiki/concepts/embodied-data-cleaning.md) 与 [HumanNet 论文](https://arxiv.org/abs/2605.06747)
- [Open X-Embodiment](../wiki/concepts/open-x-embodiment.md) 与 [OXE / RT-X 详情页](../wiki/entities/paper-open-x-embodiment.md)（[arXiv:2310.08864](https://arxiv.org/abs/2310.08864)）
- [Embodied Scaling Laws](../wiki/concepts/embodied-scaling-laws.md) 与 [EgoScale: Scaling Dexterous Manipulation with Diverse Egocentric Human Data](https://arxiv.org/html/2602.16710v1#S1)、[Introducing Isaac 0.5](https://www.perceptron.inc/blog/introducing-isaac-0-5)
- [Data Flywheel](../wiki/concepts/data-flywheel.md) 与 [Robot-Powered Data Flywheels: Deploying Robots in the Wild for Continual Data Collection and Foundation Model Adaptation](https://arxiv.org/abs/2511.19647)
- [训练数据管线（知识链汇总）](../wiki/overview/hub-data-pipeline.md)、[Motion Data Quality](../wiki/concepts/motion-data-quality.md)、[Auto-labeling Pipelines](../wiki/methods/auto-labeling-pipelines.md)

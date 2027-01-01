---
type: entity
tags: [hardware, humanoid, industry, tesla, data-collection, teleoperation, loco-manipulation, tactile-sensing]
status: complete
updated: 2027-01-01
project_id: tesla-optimus
summary: "Tesla Optimus：特斯拉通用人形机器人；2026-12-31 发布 Gen 3 视频（宣称全自主机载算力室外 1v1 足球、双机搬沙发与抓落恢复）；官方披露触觉专利 US20260310299A1 与 Optimus Academy；整机与算法栈未开源。"
related:
  - ./humanoid-robot.md
  - ./figure-ai.md
  - ./1x-technologies.md
  - ./boston-dynamics.md
  - ./patent-tesla-robot-knee-joint-assembly.md
  - ./skild-physical-self-play.md
  - ./paper-joga-humanoid-soccer.md
  - ../tasks/humanoid-soccer.md
  - ../tasks/loco-manipulation.md
  - ../tasks/teleoperation.md
  - ../concepts/sim2real.md
  - ../concepts/tactile-sensing.md
  - ../concepts/dexterous-hand-industry-core-players.md
  - ../concepts/dexterous-hand-joint-transmission-selection.md
  - ../concepts/humanoid-mass-production-engineering.md
  - ../queries/humanoid-robot-data-collection-landscape.md
sources:
  - ../../sources/sites/tesla-optimus-gen3-2026-12-31.md
  - ../../sources/blogs/wechat_embodied_epoch_optimus_gen3_2027-01-01.md
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
  - ../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md
original:
  - ../../sources/sites/tesla-optimus-gen3-2026-12-31.md
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
---

# Tesla Optimus

**Tesla Optimus** 是特斯拉的 **通用人形机器人** 项目。早期公开叙事聚焦 **VR + 外骨骼遥操作示范采数** 与 **FSD 车队视觉数据**；2026-12-31 特斯拉发布 **Optimus Gen 3** 公开视频，展示了室外 1v1 足球对抗、双机协作搬运沙发、抓落苹果后重调站位恢复、货架分拣与旋下螺母等任务，并宣称全程无遥操作、仅靠机载相机与端侧算力运行（**尚未获第三方独立核验**）。

## 一句话定义

**以类人本体、大规模数据与真机练习（Optimus Academy）及制造闭环为底座的闭源通用人形机器人项目；2026 年底发布 Gen 3 自主任务演示，但未公开规格书、源码或权重。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FSD | Full Self-Driving | 特斯拉辅助驾驶/自动驾驶软件栈，复用视觉与端到端学习经验 |
| VR | Virtual Reality | 遥操作员采数沉浸界面 |
| IL | Imitation Learning | 示范数据基础训练范式 |
| RL | Reinforcement Learning | 仿真自博弈与 Optimus Academy 真机自主练习范式 |
| MARL | Multi-Agent Reinforcement Learning | 双机 1v1 足球对抗涉及的多智能体博弈学习方向 |
| VLA | Vision-Language-Action | 招聘与公开表述中涉及的多模态基础模型方向之一 |
| DoF | Degrees of Freedom | 自由度；Gen 3 官方称躯干与手部自由度显著提升（未给数字） |
| Sim2Real | Simulation to Reality | 仿真策略向真实机器人迁移，需应对视觉、时序与动力学差异 |
| URDF | Unified Robot Description Format | 招聘中用于量产机运动学/动力学标定对照的机器人描述格式 |

## 为什么重要

- **真机自主练习与采数规模化：** 不同于依赖动捕或纯遥操作的实验室展示，特斯拉在 Q3 2026 财报沟通中明确规划向 Optimus Academy 投入 **1–2 万台** 机器人进行真机练习，同时保留全天候人类示范采数运营。
- **制造误差反哺仿真（潜在闭环）：** 检索可见的官方验证岗位要求将量产机实测刚度、背隙、摩擦与关节误差反馈给仿真建模，试图同时缩小 **Sim-to-Real Gap** 与同型机个体间的 **Real-to-Real Gap**。
- **软硬与触觉可制造性：** 专利 `US20260310299A1` 与招聘均把「曲面柔性触觉阵列 + 腱绳驱动 + 热成型/可更换外层」当作量产瓶颈来攻坚，而非只追求实验室演示精度。
- **产业对照样本：** 作为与 [Skild Physical Self-Play](./skild-physical-self-play.md)（纯闭源产业自博弈）和 [Joga](./paper-joga-humanoid-soccer.md)（开源硬件 + 短时校准学术基准）并行的头部闭源系统，适合用于区分**公开事实、工程推测与未核验宣传**。

## 核心信息

| 项 | 内容与证据状态 |
|----|------|
| **最新里程碑** | **2026-12-31 发布 Optimus Gen 3 视频**（[`@Tesla` 原帖](https://x.com/Tesla/status/2138675713834365309)）：室外 1v1 足球（另有约 3 分钟未剪辑 4–1 对抗视频）、双机搬沙发、抓落苹果恢复、货架分拣、旋下螺母。 |
| **自主性声明** | 官方与工程师称全程 *"autonomous & no teleop"*、仅机载相机与端侧算力；`@aelluswamy` 称最新检查点可连续踢球 **1 小时以上**。**未经独立第三方实测核验**。 |
| **外观与硬件** | 香槟色胸臂 + 黑色腰腿颈包覆层；官方称躯干与手部 DoF 显著提升，且面向大规模制造，但**未发布身高、体重、速度、负载、执行器数与续航规格书**。 |
| **手部与触觉** | 专利 [`US20260310299A1`](https://patents.google.com/patent/US20260310299A1/en)（2026-10-08 公开）披露 3D 柔性顺应阵列触觉传感器及可规模化成型工艺；官方招聘线索指向腱绳驱动（tendon-driven）；*The Information*（2026-09）报道可更换传感手套方案。 |
| **数据与训练** | 早期报道 VR/外骨骼遥操作采数（约 $50/h）与 FSD 车队行人数据；2026 公开表述扩展至工厂工人观察、专职采数、互联网视频、仿真现实生成器与 Optimus Academy 真机练习。 |
| **量产与芯片** | Q3 2026 财报报道确认 Fremont 早期产线起步、Austin 扩建更高产能产线；股东大会披露 AI5 瞄准 2027 年接入与量产爬坡（Gen 3 视频搭载芯片版本**未官宣**）；片尾注明当前未公开发售。 |
| **开源状态** | **未开源**（无公开代码、模型权重、数据集或完整技术报告）。 |

## 机制与架构图

```mermaid
flowchart LR
    Human["人类数据 (VR/外骨骼遥操作 · 工厂/互联网视频)"] --> Train["多范式策略训练 (公开线索: IL / 仿真 RL / 视觉+触觉端到端)"]
    Sim["仿真与现实生成器 (Reality Generator · 推测含自博弈)"] --> Train
    Train --> Academy["Optimus Academy 真机练习与部署 (自主/无遥操作声明待独立验证)"]
    Academy -->|"失败恢复与经验回流"| Train
    Factory["Fremont 量产线与标定验证 (URDF / 刚度 / 背隙 / 摩擦)"] -->|"制造误差分布反馈 (招聘线索)"| Sim
    Tactile["3D 柔性触觉阵列 (US20260310299A1 · 腱绳手线索)"] --> Academy
```

> 注：图中实线节点整合官方发布、公开专利与已核对的报道/招聘线索；**内部具体网络结构、是否存在统一通用全身跟踪器、Grok 调度以及 AI4/AI5 搭载细节均未获官方技术报告证实**。

## 核心机制

### 1. Gen 3 公开演示与证据边界（2026-12-31）

- **室外 1v1 足球与移动操作：** 官方发布主演示视频及约 3 分钟 1v1 足球视频（`Optimus A` 4–1 `Optimus B`）；工程师 Philip 称团队从室内过渡到有坡度、坑洼和泥地的室外场地，仅依赖机载传感器（主要为视觉）、无外部相机。
- **接触与恢复：** 工程师 Sahil 演示苹果被移至地面后，机器人首次抓取失败，随后重调站位并下蹲完成拾取；工程师 Julian（Julian Ibarz）展示货架商品分拣并称 Optimus Academy 用于反复试错改进；双机搬运三人沙发并绕行换位再抬起。
- **细粒度触觉操作：** `@_ankurdeka_` 原帖确认端到端「视觉 + 触觉」机载网络完成**旋下螺母（unscrew a nut）**（公众号解读泛称为「拧螺丝」，此处以英文原帖为准）。
- **与公众号估算的区分：** 「具身纪元」估算平均跑速约 4 m/s（14.4 km/h）、双机搬沙发单机静态负载约 17.5–25 kg；这些均非特斯拉官方规格值，视频本身也未公布失败重试次数。

### 2. 数据与强化学习闭环

- **三类人类数据（Q2 2026 财报沟通报道）：** 观察工厂工人、专职采数团队（含动捕/遥操作）、互联网人类操作视频；配合检索可见的 `Vision & Foundation Models, Optimus` 岗位线索（自动标注、三维重建与多模态视觉/语言/音频/触觉融合）。
- **从观察到自主练习（Q3 2026 财报沟通报道）：** Ashok Elluswamy 以「看足球赛不会踢球」比喻仅靠人类数据不足以掌握动态物理交互，须结合仿真与真机反复练习；Musk 披露计划制造约 1–2 万台机器人放入 Optimus Academy 练习。

### 3. 灵巧手、触觉传感器与可制造性

- **专利证据：** [`US20260310299A1`](https://patents.google.com/patent/US20260310299A1/en) 描述了双层柔性导电阵列基材 + 可压缩/介电中间层的 3D 柔性触觉传感器，支持贴合指尖/拇指/手掌曲面及先平面印刷后成型的可规模化工艺。
- **工程权衡：** 外层柔性皮肤保护内部传感器并提供摩擦，但过厚会衰减精细触觉、且容易磨损与产生剪切滑移，因此「可更换表层 / sensing glove」与腱绳耐久测试是公开线索中的核心方向。

### 4. 与学术/产业同类足球基准对照

| 维度 | **Tesla Optimus Gen 3（2026-12）** | **[Skild Physical Self-Play](./skild-physical-self-play.md)（2026-09）** | **[MIT Joga](./paper-joga-humanoid-soccer.md)（2026）** |
|---|---|---|---|
| **定位** | 闭源商业人形整机 | 闭源产业基础模型后训练博客 | 学术论文 + 开源 2-DoF 主动视觉颈部 |
| **场景** | 宣称室外 1v1 自主比赛（无外部传感） | 宣称 Isaac Sim 140 年自博弈后迁真机 | Unitree G1 运球/传球/射门/接球（手柄指方向） |
| **校准/对齐** | 公开招聘线索强调量产误差回流仿真 | 未披露 gap 度量与随机化配方 | 10 min PAM 视觉误差 + 10 min WB-UAN 执行器残差 |
| **量化可复核度** | 无官方规格书与成功率表；未开源 | 无 benchmark 表；未开源 | 完整消融表（平均球速 +33% 至 1.71 m/s、135° 转弯 1.2 m/s） |

## 工程实践

- **信息使用边界：** 对商业闭源人形平台做技术选型或对标时，严格区分**官方原帖/专利**、**财经与专业媒体现场核实**、**招聘岗位推断**以及**自媒体视频测算**；不要将估算跑速/负载或剪辑视频直接等同于公开 benchmark。
- **可复用研究替代：** 若需复现足球自主策略与短数据 Sim2Real 对齐，优先参考 [Joga](./paper-joga-humanoid-soccer.md) 的 PAM/WB-UAN 校准思路、[Humanoid Soccer 任务页](../tasks/humanoid-soccer.md) 的开源训练栈（如 `booster_mjlab`、`RoboNaldo`），以及 [Sim2Real 概念页](../concepts/sim2real.md)。
- **专利机构参考：** 膝关节连杆与线性执行器路线参见本库已归档的 [Tesla 膝关节专利实体页](./patent-tesla-robot-knee-joint-assembly.md)。

### 源码运行时序图

**不适用**：商业闭源人形机器人项目，截至 2027-01-01 公开资料中未提供开源控制固件、SDK、模型权重或可运行训练/推理仓库。

## 局限与风险

- **确认未开源：** 无代码、权重、数据集或技术报告，外部团队无法独立复现其足球或移动操作策略。
- **核心声明未获第三方验证：** 「全程无遥操作、仅机载视觉与端侧算力」来自特斯拉与员工陈述；剪辑视频未披露尝试次数、失败率与环境干预情况。
- **缺乏官方规格书：** 截至 2027-01-01 未公布身高、体重、自由度明细、手部执行器数、负载、续航、芯片版本（AI4 或 AI5）及最终售价；片尾明确标注当前不公开发售。
- **抓取与资料核查限制：** `tesla.com/careers` 对脚本请求返回 HTTP 403，招聘信息仅通过检索索引确认岗位与职责要点；部分财报与访谈细节未直读原始逐字稿，且视频画面未逐帧测算复核。
- **自媒体推测风险：** 公众号对「通用全身跟踪器 / Teacher-Student 蒸馏 / AI4 算力 / Grok-RUA 调度 / 4 m/s 跑速 / 17.5–25 kg 负载」的描述属合理推测或估算，不应写死为特斯拉官方已证实参数。

## 关联页面

- [人形机器人](./humanoid-robot.md) — 通用人形平台全景
- [Tesla 膝关节专利](./patent-tesla-robot-knee-joint-assembly.md) — 连杆 + 线性执行器下肢硬件线索
- [Skild Physical Self-Play](./skild-physical-self-play.md) — 同属闭源产业人形足球自博弈样本
- [MIT Joga](./paper-joga-humanoid-soccer.md) — 主动视觉与短数据感知/执行器对齐对照
- [Humanoid Soccer](../tasks/humanoid-soccer.md) — 开源人形足球任务与技术路线总览
- [Loco-Manipulation](../tasks/loco-manipulation.md) — 全身移动操作任务框架
- [Sim2Real](../concepts/sim2real.md) — 仿真到现实差异与标定方法
- [触觉传感](../concepts/tactile-sensing.md) — 柔性触觉阵列与接触反馈基础
- [灵巧手传动选型](../concepts/dexterous-hand-joint-transmission-selection.md) — 腱绳驱动与复合传动路线对比
- [人形机器人量产工程能力](../concepts/humanoid-mass-production-engineering.md) — 一致性、标定与量产闭环
- [模仿学习](../methods/imitation-learning.md) — 示范数据主要训练范式
- [遥操作](../tasks/teleoperation.md) — 遥操作员采数与控制接口
- [1X Technologies](./1x-technologies.md) · [Figure AI](./figure-ai.md) · [Boston Dynamics](./boston-dynamics.md)
- [人形数据采集地图](../queries/humanoid-robot-data-collection-landscape.md)

## 参考来源

- [Tesla Optimus Gen 3 官方公开动态与专利证据（2026-12-31）](../../sources/sites/tesla-optimus-gen3-2026-12-31.md) — `@Tesla` / `@aelluswamy` / `@_ankurdeka_` X 原帖（oEmbed 核实）、专利 `US20260310299A1` 与 *Humanoids Daily* 核查
- [具身纪元公众号《洞察｜Gen 3 的技术细节解读》（2027-01-01）](../../sources/blogs/wechat_embodied_epoch_optimus_gen3_2027-01-01.md) — 二手解读与逐项核验表
- [LeoInAI Substack 摘录](../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md) — 早期 VR/外骨骼遥操作采数与车队数据报道
- [Zane Hub 灵巧手核心玩家摘录](../../sources/blogs/wechat_zane_hub_dexterous_hand_core_players_2026-11-03.md) — 灵巧手产业格局参照

## 推荐继续阅读

- [`@Tesla` Optimus Gen 3 官方发布帖（2026-12-31）](https://x.com/Tesla/status/2138675713834365309)
- [Tesla 3D 柔性触觉阵列专利 `US20260310299A1`](https://patents.google.com/patent/US20260310299A1/en)
- [Humanoids Daily: Tesla Reveals Optimus Gen 3](https://www.humanoidsdaily.com/news/tesla-reveals-optimus-gen-3-video-soccer)
- [MIT Joga 项目页](https://joga.csail.mit.edu/) · [Skild Physical Self-Play](https://www.skild.ai/blogs/physical-self-play)

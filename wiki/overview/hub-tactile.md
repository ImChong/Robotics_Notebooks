---
type: overview
tags: [hub, hub-tactile, haptic, force, contact, visuo-tactile]
status: complete
updated: 2026-12-21
original:
  - ../../sources/papers/tactile_based_manipulation_survey_reading_hubtac.md
summary: "触觉与力觉闭环知识链汇总：覆盖触觉传感、视触觉融合、阻抗/力控与接触估计，强调「摸得着」对抓取与 loco-manip 稳定性的作用。"
---

# 触觉与力觉（知识链汇总）

> **知识链汇总**：本页是相关概念/方法的统一入口；对应策展纵深见图谱 [路线视图](../../docs/graph.html?depth=contact-manipulation) 与 [路线页](../../roadmap/depth-contact-manipulation.md)。

## 一句话定义

**触觉知识链** 研究机器人如何通过 **力、触觉与接触状态** 闭环调节交互，使抓取、装配与 loco-manip 在不确定接触下仍稳定可控。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Tactile | Tactile Sensing | 表面/接触力学感知 |
| Haptic | Haptic Feedback | 力反馈与遥操作触觉 |
| Impedance | Impedance Control | 力-位关系调节的交互控制 |
| Visuo-Tactile | Visuo-Tactile Fusion | 视觉与触觉联合表征 |
| Wrench | Wrench (Force/Torque) | 六维力/力矩测量 |

## 为什么重要

- **视觉有盲区**：遮挡、反光、透明物体下，触觉是接触真相。
- **硬位置控制在接触瞬间易崩**：需要阻抗/力控与接触估计。
- **V21 知识链主线**：从 GelSight 类传感器到全身 loco-manip 的力闭环。

## 本知识链覆盖什么

| 层次 | 典型问题 | 站内入口 |
|------|----------|----------|
| 传感 | 触觉模态与硬件 | [Tactile Sensing](../concepts/tactile-sensing.md) |
| 融合 | 视+触联合 | [Visuo-Tactile Fusion](../concepts/visuo-tactile-fusion.md) |
| 控制 | 阻抗与力控基础 | [Impedance Control](../concepts/impedance-control.md)、[Force Control Basics](../concepts/force-control-basics.md) |
| 估计 | 接触状态/力 | [Contact Estimation](../concepts/contact-estimation.md) |
| 执行 | 力位混合 | [Hybrid Force-Position Control](../concepts/hybrid-force-position-control.md) |
| 操作员渲染 | 可穿戴力触觉显示 | [HapMorph](../entities/paper-hapmorph-pneumatic-haptic-render.md)（气动 AFPA 解耦尺寸+刚度） |
| 抓取精修 | 纯触觉目标条件伺服 | [TacRefineNet](../entities/paper-tacrefinenet-tactile-grasp-refinement.md)（Siamese · 外在灵巧 regrasp · arXiv:2509.25746） |
| 传感器选型基准 | 跨模态真机 IL 对比 | [TacO](../entities/paper-taco-tactile-sensor-benchmark.md)（六传感器 × 三任务 ACT；无通用最佳模态 · arXiv:2605.21976） |
| 可变形接触安全评测 | Goal vs Safety Success | [SoftVTBench](../entities/paper-softvtbench.md)（Isaac Sim FEM + GelSight；π₀.₅ VO/VT · arXiv:2607.04234） |
| 数据+策略栈 | 力场表征 / VTLA / 触觉 WAM | [NeoteAI 𝒩₀](../entities/neoteai.md)（OpenNeoData 5k h；Foundation / VTLA / TWAM） |
| 人侧规模化采数 | 全掌压阻手套 + 手姿 + 多视角 RGB | [HumanTouch](../entities/humantouch.md)（Xspark SparkLAB；ModelScope 已发布约 100 h 首批数据；独立采集代码未列） |
| 文献索引 | 2025–2026 触觉×VLA/WM/WAM 策展 | [Awesome Touch](../entities/awesome-touch.md)（sun254667；VTLA / 视触觉 WM / Sim2Real） |
| 管线轴综述 | 多模态 + 多阶段策略–控制 | [TF-ART](../entities/paper-tf-art-tactile-force-survey.md)（arXiv:2608.07558；Awesome 清单已开源） |
| 研究范式综述 | 力学驱动 ↔ 数据驱动操作 | [Tactile-Based Robotic Manipulation](../entities/paper-tactile-based-robotic-manipulation-survey.md)（arXiv:2610.30438；Annual Review，触觉操作综述） |
| 表征学习综述 | 自监督表示 + 策略/预测/泛化管线 | [Tactile-Guided Robot Learning](../entities/paper-tactile-guided-robot-learning-survey.md)（arXiv:2610.20134；触觉学习综述） |

## 核心原理

> 依据 [Tactile-Based Robotic Manipulation 综述](../entities/paper-tactile-based-robotic-manipulation-survey.md)（arXiv:2610.30438）通读归纳。

- **力学驱动（感知→动作）**：把触觉解释为接触力/力矩、接触位置、物体位姿、滑移、外在接触等显式描述符，再用于闭环伺服、状态切换或调整底层控制参数；优点是可解释、轻量、低延迟。
- **数据驱动**：模仿学习、强化学习、VLA 与预测模型直接从数据学触觉表征与策略；朴素地把触觉当额外输入常无增益，需专门的表征、融合或力输出设计。
- **触觉本质是间接测量**：传感器测的是接触引起的形变，且强依赖具体硬件。

## 工程实践

- 选传感硬件前，先看[七类触觉传感路线](../entities/article-padilla-paxton-tactile-sensing-landscape.md)，把接触位置、持续压力和滑移事件分开定义验收条件。

- 需要低延迟反应时，常让慢速视觉策略与高频低维触觉（F/T、标记位移）策略分层，或输出力目标并交给阻抗/导纳控制执行。
- 仿真训练倾向使用二值接触、接触位置等低维触觉以缩小 sim-to-real 差距；涉及力估计、摩擦、滑移时需更高保真度。
- 选型建议见上表中的 TacO 基准与各传感器页；传感器耐久、延迟与易集成与信号丰富度同样重要（综述观点）。

## 局限

- 传感器异构使数据集与模型难以跨硬件复用；缺少统一评测任务，多数工作为窄任务成功率。
- 触觉 VLA 多为一任务一策略，泛化论证薄弱；触觉世界模型目前只在短时程接触反应任务上见效。
- 力学驱动方法在接触复杂、难建模时退化；真机触觉 RL 受数据成本与传感器磨损限制。

## 继续阅读

- [机器人皮肤四条路线与整手验收](../entities/article-robotics-forward-robot-skin-2026.md)：从七家访谈提炼空抓、温升与零漂、磨损和换件复标的核查项。

- [Tactile-Based Robotic Manipulation 综述](../entities/paper-tactile-based-robotic-manipulation-survey.md)、[Tactile-Guided Robot Learning 综述](../entities/paper-tactile-guided-robot-learning-survey.md)、[TF-ART](../entities/paper-tf-art-tactile-force-survey.md)
- [Tactile Sensing](../concepts/tactile-sensing.md)、[Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md)

## 架构与路线图

```mermaid
flowchart TD
    S["触觉与力感知硬件 (GelSight 视触觉 / 压阻手套 / 六维 F/T)"] --> P1["力学驱动路径 (感知→显式描述符)"]
    S --> P2["数据驱动路径 (表征学习与策略)"]
    P1 --> D1["接触力/力矩 · 接触位置 · 物体位姿 · 滑移 · 外在接触"]
    D1 --> C1["闭环伺服 / 状态切换 / 阻抗与导纳控制"]
    P2 --> D2["自监督表征 / 视触觉融合 (VTLA / TWAM / ACT)"]
    D2 --> F1["分层控制 (慢速视觉策略 + 高频低维触觉策略)"]
    F1 --> C1
    S2R["仿真基准与迁移 (TacO 跨模态对比 / SoftVTBench FEM)"] --> P2
    DATA["大规模数据采集 (OpenNeoData 5k h / HumanTouch 100 h)"] --> P2
    C1 --> APP["抓取精修 · 可变形安全操作 · 全身 Loco-Manip"]
```

## 与其他知识链的关系

- **[抓取](./hub-grasp.md)**：稳定抓取依赖力闭环。
- **[WBC](./hub-wbc.md)**：全身力分配与接触约束。
- **[通信协议](./hub-communication.md)**：EtherCAT 等低延迟总线服务力控环路。

## 关联页面

- [SimpleTouch](../entities/paper-simpletouch.md) — 基于任务示范训练触觉专家的 VLA

- [HapMorph（论文实体）](../entities/paper-hapmorph-pneumatic-haptic-render.md) — VR/遥操作操作员侧可穿戴气动触觉
- [TacRefineNet（论文实体）](../entities/paper-tacrefinenet-tactile-grasp-refinement.md) — 边缘突出物体的纯触觉抓取精修
- [TacO（触觉传感器操作基准）](../entities/paper-taco-tactile-sensor-benchmark.md) — 跨模态触觉硬件 × 真机 ACT 选型证据
- [SoftVTBench（可变形视触觉安全基准）](../entities/paper-softvtbench.md) — Goal/Safety Success；触觉抬高软体安全率
- [HumanTouch（人手全掌触觉采集）](../entities/humantouch.md) — 可校准/质控的人侧视–触–运动数据（ModelScope 已公开首批约 100 h）
- [NeoteAI / 𝒩₀ 三件套](../entities/neoteai.md) — OpenNeoData + NeoForce + VTLA/TWAM
- [Awesome Touch（精选集）](../entities/awesome-touch.md) — 触觉 VLA / 视触觉 WM / Tactile WAM 近期文献索引
- [TF-ART 触觉/力觉综述](../entities/paper-tf-art-tactile-force-survey.md) — 管线轴 taxonomy；与 Touch 清单互补
- [Tactile-Based Robotic Manipulation 综述](../entities/paper-tactile-based-robotic-manipulation-survey.md) — 力学驱动与数据驱动操作的研究脉络
- [Tactile-Guided Robot Learning 综述](../entities/paper-tactile-guided-robot-learning-survey.md) — 自监督触觉表征、策略学习、预测和泛化
- [接触–预测–适应 10 篇技术地图](./contact-predict-adapt-10-papers-technology-map.md) — 把接触接到预测/适应横切面
- [Teleoperation](../tasks/teleoperation.md) — 操作员力反馈与示范采集
- [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md)
- [Contact Dynamics](../concepts/contact-dynamics.md)
- [Safe Real-World RL Fine-Tuning](../concepts/safe-real-world-rl-fine-tuning.md)（接触安全）

## 参考来源

- 本库归纳自 [Tactile Sensing](../concepts/tactile-sensing.md)、[Visuo-Tactile Fusion](../concepts/visuo-tactile-fusion.md)、[Impedance Control](../concepts/impedance-control.md)
- **ingest 档案：** [sources/papers/hapmorph_arxiv_2509_05433.md](../../sources/papers/hapmorph_arxiv_2509_05433.md) — HapMorph 可穿戴气动多维触觉渲染（arXiv:2509.05433）
- **ingest 档案：** [sources/papers/tacrefinenet_arxiv_2509_25746.md](../../sources/papers/tacrefinenet_arxiv_2509_25746.md) — TacRefineNet 多指触觉抓取精修（arXiv:2509.25746）
- **ingest 档案：** [sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md](../../sources/papers/taco_tactile_sensor_benchmark_arxiv_2605_21976.md) — TacO 触觉传感器真机 IL 基准（arXiv:2605.21976）
- **ingest 档案：** [sources/papers/softvtbench_arxiv_2607_04234.md](../../sources/papers/softvtbench_arxiv_2607_04234.md) — SoftVTBench 可变形视触觉安全基准（arXiv:2607.04234）
- **ingest 档案：** [sources/sites/humantouch-xsparkai.md](../../sources/sites/humantouch-xsparkai.md) — HumanTouch 人手全掌触觉采集（Xspark SparkLAB）
- **ingest 档案：** [sources/papers/n0_foundation.md](../../sources/papers/n0_foundation.md) — 𝒩₀-Foundation / OpenNeoData
- **ingest 档案：** [sources/papers/tactile_based_robotic_manipulation_survey_arxiv_2610_30438.md](../../sources/papers/tactile_based_robotic_manipulation_survey_arxiv_2610_30438.md) — 力学驱动与数据驱动触觉操作综述（arXiv:2610.30438）
- **ingest 档案：** [sources/papers/tactile_guided_survey_arxiv_2610_20134.md](../../sources/papers/tactile_guided_survey_arxiv_2610_20134.md) — 触觉表示、策略与泛化综述（arXiv:2610.20134）
- **ingest 档案：** [sources/repos/awesome-touch.md](../../sources/repos/awesome-touch.md) — Awesome Touch 触觉操作策展清单
- 知识链定义：[docs/depth-filters.js](../../docs/depth-filters.js)（`tactile` 命中规则）

---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2510.04353"
summary: "当人形机器人需要用手去推墙、撑天花板、按在斜面/不平表面上完成作业时，多了几个接触点反而让稳定性更难算、更易崩——操作员一个看似合理的指令就可能让某个关节力矩饱和或让手打滑。本文提出稳定性感知的重定向（stability-aware retargeting）：用 actuation-aware 的质心稳定区域度量「现在离失稳还有多远」，再解析地算出稳定裕度对接触点/关节位形的梯度，从而在遥操作回路里实时、低开销地微调接触位置与上身姿态，把机器人往更稳的位形拉，同时仍尊重操作员的高层意图。"
original: ../../sources/papers/humanoid_pnb_stability-aware-retargeting-for-humanoid-multi-c.md
sources:
  - ../../sources/papers/humanoid_pnb_stability-aware-retargeting-for-humanoid-multi-c.md
related:
  - ../overview/paper-notebook-category-07-teleoperation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Stability-Aware Retargeting for Humanoid Multi-Contact Teleoperation

**Stability-Aware Retargeting for Humanoid Multi-Contact Teleoperation** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：07_Teleoperation），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

当人形机器人需要用手去推墙、撑天花板、按在斜面/不平表面上完成作业时，多了几个接触点反而让稳定性更难算、更易崩——操作员一个看似合理的指令就可能让某个关节力矩饱和或让手打滑。本文提出稳定性感知的重定向（stability-aware retargeting）：用 actuation-aware 的质心稳定区域度量「现在离失稳还有多远」，再解析地算出稳定裕度对接触点/关节位形的梯度，从而在遥操作回路里实时、低开销地微调接触位置与上身姿态，把机器人往更稳的位形拉，同时仍尊重操作员的高层意图。

## 英文缩写速查

| 缩写 | 全称 | 解释 |
|---|---|---|
| CoM | Center of Mass | 质心 |
| LP | Linear Program | 线性规划（求稳定区域边界用） |
| IK | Inverse Kinematics | 逆运动学 |
| RA-L | Robotics and Automation Letters | IEEE 机器人快报 |
| DoF | Degrees of Freedom | 自由度 |

## 为什么重要

- **多接触作业落地**：给"用手撑环境做活"的遥操作提供了实时稳定性护栏，是 loco-manipulation 走向真实场景的关键一环
- **可微稳定性度量**：把"离失稳多远"做成可微标量并高效求梯度，可被 RL 奖励、MPC 代价、共享自治等多处复用
- **共享自治(shared autonomy)范式**：示范了"听人 + 自动兜底"的好分工：人给意图，系统在零空间里保平衡
- **与算法/界面路线互补**：同模块 [SEW-Mimic](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/SEW-Mimic__Closed-Form_Geometric_Retargeting_Solver_for_Upper_Body_Humanoid_Teleoperation/SEW-Mimic__Closed-Form_Geometric_Retargeting_Solver_for_Upper_Body_Humanoid_Teleoperation.html) 解决"重定向到哪"，本文解决"重定向时别失稳"

## 流程总览

```mermaid
flowchart TD
    U["操作员：Valve Index VR 手柄 + 头显"] --> IK
    U --> CoMin["摇杆设定 CoM 目标；手动触发支撑手加载 / 卸载"]
    CoMin --> IK
    subgraph SA["稳定性分析"]
        S1["稳定区域 LP（摩擦锥 + 关节力矩约束），18 个固定查询方向"] --> S2["稳定裕度 m = CoM 到区域边界最小距离"]
        S2 --> S3["LP 灵敏度分析：对接触点 / 位形的解析梯度"]
    end
    S2 -->|"CoM 约束 m ≥ mmin"| IK
    S3 --> CR["接触重定向：接触前预览稳定区域，沿墙面平面按面积梯度调整支撑手位置"]
    S3 --> PR["姿态重定向：接触后在零空间按裕度梯度调整支撑手朝向 / 胸 / 骨盆 / CoM 高度"]
    PR -.- M["三档：正常 / 重定向 / 冻结（Eq.15），冻结用于避免状态来回切换"]
    CR --> IK["IK 模块（QP）：计算全身期望速度"]
    PR --> IK
    IK --> WBC["全身控制器 + 状态估计"]
    WBC --> R["人形机器人（液压下肢 + 电驱上肢）"]
    R -->|"当前位形与接触"| SA
```

图依据：论文 §IV-A~D / Fig. 4（控制流）、§III 稳定性分析、§V 实时集成

## 核心机制

1. **稳定裕度的解析梯度**：用 LP 灵敏度分析一次性算出稳定裕度对接触点/位形的方向梯度，避免反复重解 LP，做到 kHz 级实时。
2. **稳定性感知重定向框架**：把梯度直接嵌进遥操作 IK/QP，**接触点 + 上身姿态**双管齐下扩大稳定区域。
3. **不抢操作员控制权的耦合方式**：零空间投影 + 三档策略 + 迟滞，让"稳定性改善"作为操作员意图的补充而非覆盖。
4. **仿真 + 真机双验证**：在 IHMC 液压-电驱人形上完成多接触取物，量化证明裕度提升与抗扰/力矩裕度的相关性。

方法拆解（深读笔记小节）：稳定性度量：actuation-aware 质心稳定区域；核心招式：稳定裕度的解析梯度（LP 灵敏度分析）；重定向：把梯度注入遥操作 IK；何时改写操作员指令（三档策略 + 迟滞）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

遥操作人形机器人做 loco-manipulation 时，常需要**手部接触环境**来辅助平衡或施力（撑墙、按住、推门）。但一旦接触面**不共面、不规则**，问题就来了：

- **失稳与打滑**：手的接触力方向受限于摩擦锥，操作员随手给的指令可能让接触点滑掉； - **电机力矩饱和**：多接触下重力/外力如何在关节间分配很敏感，某个关节很容易先到力矩极限，机器人"使不上劲"； - **操作员看不见这些约束**：VR 里的人只知道"我想把手放那儿"，对机器人当前**离失稳/饱和有多近**毫无感知。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 07_Teleoperation |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/Stability-Aware_Retargeting_for_Humanoid_Multi-Contact_Teleoperation/Stability-Aware_Retargeting_for_Humanoid_Multi-Contact_Teleoperation.html> |
| arXiv | <https://arxiv.org/abs/2510.04353> |
| 机构 | **IHMC**（Florida Institute for Human and Machine Cognition，佛罗里达人机认知研究所） |
| 作者 | **Stephen McCrory**, Romeo Orsolino, Dhruv Thanki, Luigi Penco, **Robert Griffin** |
| 发表 | 2025-10-05（arXiv） |
| 源码 | 截至当前未见公开仓库（论文未给出 GitHub / 项目页链接） |
| 笔记阅读日期 | 2026-06-16 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**这篇管的不是「重定向到哪」，而是「重定向时别失稳」：把 actuation-aware 质心稳定区域做成可微裕度，让遥操作回路能在不夺走操作员控制权的前提下，把机器人往更稳的位形拉。**

- 真正的技术关键是 **LP 灵敏度分析**：一次性得到稳定裕度对接触点与位形的解析梯度，免去反复重解 LP，才够 kHz 级实时嵌进遥操作 IK/QP。
- 共享自治的分寸靠工程细节保证：零空间投影 + 三档策略 + 迟滞，使稳定性修正成为操作员意图的补充而非覆盖。
- 适用边界是多接触作业——撑墙、撑天花板、按在斜面/不平表面这类接触面不共面、不规则的情形；它盯住的两个失败模式正是摩擦锥外打滑与关节力矩饱和。
- 可复用性大于本文用法：可微的稳定裕度还能进 RL 奖励、MPC 代价与共享自治，不必绑定遥操作场景。
- 与同模块的 SEW-Mimic 互补：后者给「重定向到哪」的闭式几何解，本文提供「重定向时」的稳定护栏。
- 落地状态：在 IHMC 液压-电驱人形上完成仿真与真机双验证，但截至记录日未见公开仓库。

## 与其他工作对比

- 与 [paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [动作重定向](../methods/motion-retargeting-gmr.md) — 延伸阅读，对照跨本体运动映射问题。
- [遥操作](../tasks/teleoperation.md) — 延伸阅读，了解操作员与机器人之间的控制接口。

## 关联页面

- 分类父节点：[paper-notebook-category-07-teleoperation](../overview/paper-notebook-category-07-teleoperation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 参考来源

- [humanoid_pnb_stability-aware-retargeting-for-humanoid-multi-c.md](../../sources/papers/humanoid_pnb_stability-aware-retargeting-for-humanoid-multi-c.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/Stability-Aware_Retargeting_for_Humanoid_Multi-Contact_Teleoperation/Stability-Aware_Retargeting_for_Humanoid_Multi-Contact_Teleoperation.html>
- 论文：<https://arxiv.org/abs/2510.04353>
- [arXiv PDF](https://arxiv.org/pdf/2510.04353)：已通读方法部分（实验与附录以略读为准）：摘要、§I-II 背景（稳定区域 LP、LP 灵敏度分析）、§III 稳定性分析、§IV 稳定性感知遥操作（框架、重定向策略、接触与姿态重定向）、§V 实时控制器集成；实验仅略读。

## 推荐继续阅读

- [机器人论文阅读笔记：Stability-Aware Retargeting for Humanoid Multi-Contact Teleoperation](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/07_Teleoperation/Stability-Aware_Retargeting_for_Humanoid_Multi-Contact_Teleoperation/Stability-Aware_Retargeting_for_Humanoid_Multi-Contact_Teleoperation.html)

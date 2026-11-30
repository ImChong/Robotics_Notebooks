---
type: entity
project_id: aegis-vla
arxiv: "2611.33993"
tags: [paper, robotics, hit, usc, yinwang, nus]
status: complete
updated: 2026-11-30
summary: "用目标和末端轨迹预测提出有限动作修正，再以可靠性门控决定是否应用。"
original:
  - ../../sources/papers/aegis-vla_arxiv_2611_33993.md
sources:
  - ../../sources/papers/aegis-vla_arxiv_2611_33993.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ./paper-foveawam.md
  - ../../roadmap/depth-wam.md
---

# 只在预测可靠时修正动作 / Aegis-VLA: Reliability-Gated Action Refinement via a Trajectory World Model for Dynamic Object Manipulation

## 一句话定义

用目标和末端轨迹预测提出有限动作修正，再以可靠性门控决定是否应用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action Model | 视觉语言动作模型 |
| TWM | Trajectory World Model | 轨迹世界模型 |
| DOM | Dynamic Object Manipulation | 动态物体操作 |

## 核心信息

- **作者／机构：** Lennox Wei 等；哈尔滨工业大学、南加州大学、引望智能技术、新加坡国立大学
- **提交／版本：** 11 月 25 日；[arXiv:2611.33993v1](https://arxiv.org/abs/2611.33993v1)
- **公开实现：** 未核实项目公开实现。

## 为什么重要

预测目标准并不意味着补丁对已有高质量动作有帮助。

## 核心原理

1. 轨迹模型根据双视角和末端历史融合运动学外推与残差，预测 25 Hz 的 16 步轨迹及不确定性；仅对机械臂应用有界修正，保留夹爪动作。
2. 比较仅用历史与条件化原动作的末端预测，取差异提出有界手臂修正。
3. 门控用相对示范的改善监督训练，推理再结合不确定性与预计末端距离；拒绝时保持原动作。

## 流程总览

```mermaid
flowchart LR
  A["视觉与状态历史"] --> B
  B["目标轨迹和不确定性"] --> C
  C["两种末端预测差分"] --> D
  D["候选动作补丁"] --> E
  E["按可靠性应用或保留原动作"]
```

## 源码运行时序图

不适用。未核实项目公开实现。

## 实验与评测

DOM 仿真 1,800 次，56.72% 对作者复现 DynamicVLA 45.44%，差 11.28 个百分点；新增约 2.45M 可训练参数。独立训练无门控版本为 50.56%，把完整模型的门控改成固定强度只得 17.78%；两项消融回答不同问题。RTX 4090 合成输入的 20 步动作块延迟约 227.06→239.31 ms，不是端到端。

## 结论

用目标和末端轨迹预测提出有限动作修正，再以可靠性门控决定是否应用。

- 同步记录原动作、候选补丁、门控与施加后效果。
- 两者都聚焦动态操作。FoveaWAM 精细预测目标位姿，Aegis-VLA 另学习是否授权动作补丁及其强度。
- 只在论文仿真基准核实，不能外推真机和新动态分布；门控置信度不等同于安全证明。

## 与其他工作对比

- [FoveaWAM](paper-foveawam.md)：两者都聚焦动态操作。FoveaWAM 精细预测目标位姿，Aegis-VLA 另学习是否授权动作补丁及其强度。

## 工程实践

同步记录原动作、候选补丁、门控与施加后效果；同时看误修与漏修。

## 局限与风险

只在论文仿真基准核实，不能外推真机和新动态分布；门控置信度不等同于安全证明。

## 关联页面

- [方法背景](../methods/generative-world-models.md)
- [相关任务](../tasks/manipulation.md)
- [学习路线 Stage 4](../../roadmap/depth-wam.md)

## 参考来源

- [原文核验与版本归档](../../sources/papers/aegis-vla_arxiv_2611_33993.md)


## 推荐继续阅读

- [原文入口](https://arxiv.org/abs/2611.33993v1) · [PDF](https://arxiv.org/pdf/2611.33993v1) · [HTML](https://arxiv.org/html/2611.33993v1)

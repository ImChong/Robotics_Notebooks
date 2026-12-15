---
type: entity
project_id: shadow-humanoid-control
tags: [paper, humanoid, locomotion, world-model, terrain]
status: complete
updated: 2026-12-15
arxiv: "2612.18505"
summary: "用平地动作与独立采样地形训练可微世界模型，把落脚和承重反馈传回动作，再将特权教师迁移到机载深度学生。"
original: ../../sources/papers/shadow_arxiv_2612_18505.md
sources:
  - ../../sources/papers/shadow_arxiv_2612_18505.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ./paper-p-bfm.md
  - ./paper-supermimic.md
  - ./terrain-grounded-imagination.md
  - ./unitree-g1.md
---

# SHADOW：用地形与接触梯度引导通用人形控制 | SHADOW: Steering Generalist Humanoid Control through Terrain and Contact Gradients

## 一句话定义

不重做适配地形的动作参考，而是让控制器在跟踪平地参考时自己调整脚落在哪、何时承重，并练习跌倒后起身。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| FK | Forward Kinematics | 用预测姿态重算脚底和地形的相对几何 |
| DAgger | Dataset Aggregation | 在学生实际访问的状态上收集教师监督 |
| MPJPE-L | Root-relative Mean Per Joint Position Error | 衡量相对根部的关键点误差，不等于全局位置误差 |

## 为什么重要

同一段平地参考在楼梯上不能逐帧照搬：脚踩到台阶边缘时，上身姿态即使跟对，也可能失去可靠支撑。SHADOW 保留参考动作，改变训练时对地形和接触的反馈。

## 核心原理

- **连杆梯度：** 想象滚动的每一步都用预测姿态做 FK，重算地形相对特征，让接触奖励能通过这个几何关系回传到更早动作。接触头估计脚承重概率，不是测得的真机力。
- **平面落脚梯度：** 台阶高度图在格内近似常数，直接求导通常为零。用脚底附近采样的有限差分提供反向方向，前向代价不变。
- **跌倒恢复：** 普通跌倒不立即截断训练，加入起身代价和偏离参考的初始状态。特权高度图教师先用 DAgger 蒸馏给深度学生，再在世界模型中微调。部署只跑学生，不做在线世界模型滚动。

```mermaid
flowchart LR
  A["平地参考 + 独立采样地形"] --> B["仿真收集状态与接触"]
  B --> C["拟合地形条件世界模型"]
  C --> D["想象滚动：FK、承重概率、落脚代理梯度"]
  D --> E["梯度更新高度图教师"]
  E --> B
  E --> F["DAgger 蒸馏 + 世界模型微调"]
  F --> G["机载深度与本体感知 → 关节目标"]
```

## 实验与评测

| 证据 | 作者报告 | 适用范围 |
|---|---|---|
| 梯度消融，§IV-G/H | 固定同一个世界模型，切断连杆梯度后，16 步步态奖励变化与仿真的余弦相似度从 0.48 降至 0.12 | 与另训教师的对照是两项实验；无连杆梯度教师跟踪成功率 84.3%，其余变体至少 88.0% |
| 地形跟踪，§IV-C/D | 相对 P-BFM，LaFAN 七类地形的根相对 MPJPE 降低 29%；下楼跨高度变化时，全脚掌支撑从 55.2% 升至 78.3% | 脚掌支撑统计合并 LaFAN 和 BONES-SEED，非真机跌倒率 |
| 留出和推扰，§IV-C/E | BONES-SEED 9,016 段留出动作、77,098 次仿真试验，跟踪成功率 98.1%；LaFAN 五秒推扰恢复从 40.2% 升至 66.4% | 仿真跟踪成功要求不跌倒且满足整段及最后一秒的误差约束；推扰恢复另按速度与朝向判定 |
| 真机，§IV-A 与图 6 | 29 自由度 Unitree G1，RealSense D435i，机载学生 50 Hz；展示跨台阶、跌倒后起身及遥操跟踪 | 真机是演示，非 98.1% 成功率的来源；遥操拾放不等于自主任务规划 |

## 与其他工作对比

[SuperMimic](./paper-supermimic.md) 同样通过可微世界模型学习跟踪。SHADOW 论文采用官方实现重训该基线，区别在于训练显式连接地形几何、承重与梯度，并部署深度学生。[P-BFM](./paper-p-bfm.md) 也是深度感知策略，论文对照使用其发布的策略。[Terrain-Grounded Imagination](./terrain-grounded-imagination.md) 可对照地形如何进入世界模型，不能把不同平台、动作接口或评测分数直接横比。

## 工程实践

复核优先拆开脚掌支撑、跟踪误差、跌倒、恢复时间四项。在同一参考窗口和地形上做配对比较，再单独检查深度学生遇到遮挡、边缘缺测和执行器参数偏移时的退化。上述是由论文对照导出的建议，不是已执行的复现实验。

## 局限与风险

训练参考只有 44 个平地片段；留出动作规模不能代替留出传感器或真机验证。仿真中的接触概率校准也不能当作机载承重估计的独立验证。未核实到作者公开的训练仓库或权重，流程图来自论文，不是源码时序图。

## 结论

SHADOW 的主要证据是：在同一控制器中保留平地参考，并用地形几何和接触反馈引导动作学习，可改善仿真落脚和恢复；真机展示了部署可行性，未给出同规模的成功率。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [楼梯与障碍感知运动](../tasks/stair-obstacle-perceptive-locomotion.md)
- [Unitree G1](./unitree-g1.md)

## 参考来源

- [论文原文 v1](https://arxiv.org/html/2612.18505v1)
- [原文核对记录](../../sources/papers/shadow_arxiv_2612_18505.md)

## 推荐继续阅读

先看论文图 2 的训练/部署分界，再在 §IV-G/H 对照教师重训与固定模型梯度检验。

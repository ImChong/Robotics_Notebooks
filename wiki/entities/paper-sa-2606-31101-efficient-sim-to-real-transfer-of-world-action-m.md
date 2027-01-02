---
type: entity
tags: [paper, curated-index, awesome-real2sim2real, sun254667-r2s2r]
status: complete
updated: 2027-01-02
arxiv: "2606.31101"
venue: "arXiv 2026"
summary: "Presents the first zero-shot sim-to-real transfer of a world-action model for robotic manipulation. Achieves 35% average success across four real-world tasks using fully automated simulation demonstrations"
related:
  - ../entities/awesome-real2sim2real.md
  - ../overview/sun-awesome-r2s2r-technology-map.md
  - ../methods/reinforcement-learning.md
  - ../methods/crisp-real2sim.md
  - ../tasks/locomotion.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/sun_awesome_r2s2r_2606_31101_efficient-sim-to-real-transfer-of-world.md
  - ../../sources/papers/sun_awesome_r2s2r_catalog.md
  - ../../sources/repos/awesome-real2sim2real.md
original: ../../sources/papers/sun_awesome_r2s2r_2606_31101_efficient-sim-to-real-transfer-of-world.md
authors:
  - "Zixing Wang"
  - "Kausik Sivakumar"
  - "Jinghuan Shang"
  - "Yafei Hu"
  - "Zhaoming Xie"
  - "Ran Gong"
  - "Xiaohan Zhang"
  - "Karl Schmeckpeper"
---

# Efficient Sim-to-Real Transfer of World-Action Models from Synthetic Priors

**Efficient Sim-to-Real Transfer of World-Action Models from Synthetic Priors** 收录于 [Awesome-Real2Sim2Real](https://github.com/sun254667/Awesome-Real2Sim2Real) **第 009/063** 篇，分组 **22 Zero-Shot Sim2Real**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.31101v1 作者元数据](https://arxiv.org/abs/2606.31101v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Presents the first zero-shot sim-to-real transfer of a world-action model for robotic manipulation. Achieves 35% average success across four real-world tasks using fully automated simulation demonstrations

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真策略迁移到真机 |
| Real2Sim | Real to Simulation | 真机数据重建/校准仿真 |
| R2S2R | Real2Sim2Real | 真机→仿真→真机闭环 |
| DR | Domain Randomization | 域随机化 |

## 为什么重要

- Presents the first zero-shot sim-to-real transfer of a world-action model for robotic manipulation. Achieves 35% average success across four real-world tasks using fully automated simulation demonstrations
- 想横向对照同一分组的其他工作，可以从 [Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["GPU 加速仿真环境 + 域随机化（纹理、相机位姿、光照、物体摆放）"] --> B["AnyTask：基础模型引导的运动规划（ViPR）自动生成专家演示"]
    B --> C["每任务约 800 条合成演示（RGB 观测 + 末端执行器动作轨迹）"]
    C --> D["Cosmos Policy 单阶段后训练：动作、未来观测、价值编码为潜帧，统一扩散过程"]
    P["预训练视频扩散模型 Cosmos-Predict2"] --> D
    D --> E["零样本部署 Franka Research 3：腕部与第三人称固定 RGB 视角输入"]
    E --> F["策略输出动作并预测未来 RGB 帧"]
```

图依据：论文 §2.1–2.4（该论文为短篇早期结果，无独立架构图）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 009/063 |
| 分组 | 22 Zero-Shot Sim2Real |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.31101> |

## 核心机制（归纳）

### 策展导读要点

Presents the first zero-shot sim-to-real transfer of a world-action model for robotic manipulation. Achieves 35% average success across four real-world tasks using fully automated simulation demonstrations

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.31101) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-r2s2r-technology-map.md) 的 **22 Zero-Shot Sim2Real** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Efficient Sim-to-Real Transfer of World-Action Models from Synthetic Priors」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **22 Zero-Shot Sim2Real**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 依据 [arXiv:2606.31101](https://arxiv.org/abs/2606.31101) 核对的方法与实验设置进行设计对比；复现前需重点核实输入观测分辨率、控制频率、训练数据配比与真机硬件接口约束。

## 源码运行时序图

**不适用**（经核对 arXiv:2606.31101 PDF 全文与相关归档，截至目前论文未发布可运行的官方开源代码/训练推理脚本或仓库仅含占位 README；工程复现需依据论文方法节自建或等待官方发布）。

## 关联页面

- 列表实体：[Awesome-Real2Sim2Real](../entities/awesome-real2sim2real.md)
- 技术地图：[Awesome-Real2Sim2Real 技术地图](../overview/sun-awesome-r2s2r-technology-map.md)
- 方法/任务：[reinforcement-learning.md](../methods/reinforcement-learning.md)、[locomotion.md](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/sun_awesome_r2s2r_2606_31101_efficient-sim-to-real-transfer-of-world.md`](../../sources/papers/sun_awesome_r2s2r_2606_31101_efficient-sim-to-real-transfer-of-world.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_r2s2r_catalog.md`](../../sources/papers/sun_awesome_r2s2r_catalog.md) — 列表总表
- [`sources/repos/awesome-real2sim2real.md`](../../sources/repos/awesome-real2sim2real.md)
- 论文：<https://arxiv.org/abs/2606.31101>
- [arXiv PDF](https://arxiv.org/pdf/2606.31101)：已通读方法部分（实验与附录以略读为准）：§1 Motivation、§2.1 Cosmos Policy、§2.2 仿真与演示生成、§2.3 训练、§2.4 零样本迁移（全文仅 3 页）

## 推荐继续阅读

- [Awesome-Real2Sim2Real 仓库](https://github.com/sun254667/Awesome-Real2Sim2Real)
- [原文](https://arxiv.org/abs/2606.31101)

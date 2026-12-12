---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
summary: "Foundation world model that generates interactive, controllable 3D environments. <!-- tags: paper, framework -->"
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
sources:
  - ../../sources/sites/last500-20261212-0087-painode-374-genie2deepmind.md
  - ../../sources/repos/pai_awesome_paper_374_genie-2-deepmind.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/sites/last500-20261212-0087-painode-374-genie2deepmind.md
---

# Genie 2 (DeepMind)

**Genie 2 (DeepMind)** 收录于 awesome-physical-ai（natnew）**第 374/384** 条，分组 **World Models**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Foundation world model that generates interactive, controllable 3D environments. <!-- tags: paper, framework -->

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| RFM | Robotics Foundation Model | 机器人基础模型 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Foundation world model that generates interactive, controllable 3D environments. <!-- tags: paper, framework -->
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 374/384 |
| 分组 | World Models |
| 来源清单 | natnew |
| 主链接 | <https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/> |

## 核心机制（归纳）

### 策展导读要点

Foundation world model that generates interactive, controllable 3D environments. <!-- tags: paper, framework -->

本页不复述论文公式与完整实验表；工程落地请回到原文 / 项目页，并对照站内 VLA、Sim2Real 或任务页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/) 为准。
- 横向对照请回到 [技术地图](../overview/awesome-physical-ai-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比，只给出清单坐标。
- 与站内 **深度论文实体** 的分界：深度页承载机构、实验表与源码运行时序；本页只承载清单导读锚点。同一 arXiv 若已存在深度页，应以深度页为准。
- 两份同名清单可能对同一工作给出不同链接（项目页 / arXiv / GitHub）；以本页主链接与技术地图为准。

## 结论

**这一页能给你的是「Genie 2 (DeepMind)」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

1. **策展坐标** — 分组 **World Models**，来源 natnew。
2. **适用边界** — 本页不能替代原文 PDF / 官方文档；开源状态以项目页实际链接为准。
3. **以深读页为准** — 若站内已有这篇的深读页，以那一页为准；本页只是清单入口。
4. **怎么深读** — 要深读这篇，建议直接从原文入手。

## 源码运行时序图

**不适用**（本页未逐仓核对 README 里的训练 / 推理入口；清单标注的仓库链接可能滞后，复现前请先打开项目页核对）。

## 机制与架构图

```mermaid
flowchart LR
    CAT["awesome-physical-ai (natnew #374/384)"] --> GRP["分组: World Models (paper)"]
    GRP --> ENT["Genie 2 (DeepMind)"]
    ENT --> WM["核心能力 (生成交互式可控 3D 环境的基础世界模型)"]
    ENT --> OFF["官方博客入口 (DeepMind Genie 2)"]
    ENT --> MAP["站内关联 (技术地图 / Generative World Models / VLA)"]
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 工程实践：复核边界

这是实时可交互演示与未来训练方向，不能把虚拟环境视觉可信度当作真实物理准确度。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Robot Simulation Scene Generation · 机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：Genie 2 通过基础世界模型生成可交互、可控的三维环境，可作为仿真场景生成与反事实训练环境构建的前沿探索路径。
- [Video Generation and Editing Workflow · 视频生成与编辑流程](../methods/video-generation-workflow.md)：Genie 2 基于动作条件的时序生成模型实时合成交互式三维世界画面，与可控视频生成流程高度相关。

## 参考来源

- [一手原文核对](../../sources/sites/last500-20261212-0087-painode-374-genie2deepmind.md)：官方报告自回归潜空间扩散按帧使用控制输入和历史 latent；部分样例能保持较长一致性，但所示交互持续时间和对象是发布选例。

- [`sources/repos/pai_awesome_paper_374_genie-2-deepmind.md`](../../sources/repos/pai_awesome_paper_374_genie-2-deepmind.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/)

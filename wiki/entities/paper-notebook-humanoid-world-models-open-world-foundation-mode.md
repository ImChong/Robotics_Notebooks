---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
arxiv: "2506.01182"
summary: "人形以类人形态特别适合在为人设计的环境里交互，但让它在复杂开放世界里推理、规划、行动仍难。本文提出轻量、开源的人形世界模型：以人形控制输入为条件，预测未来的第一视角视频。作者训练两类生成模型——掩码 Transformer（Masked Transformers）与流匹配（Flow-Matching）——于 100 小时演示数据；并通过参数共享技术，在性能与视觉保真几乎无损的前提下把模型缩小 33–53%，使其能部署在1–2 张 GPU 的有限算力上，面向学术与小实验室。"
original: ../../sources/papers/humanoid_pnb_humanoid-world-models.md
sources:
  - ../../sources/papers/humanoid_pnb_humanoid-world-models.md
related:
  - ../overview/paper-notebook-category-11-simulation-benchmark.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Humanoid World Models

**Humanoid World Models: Open World Foundation Models for Humanoid Robotics** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：11_Simulation_Benchmark），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

人形以类人形态特别适合在为人设计的环境里交互，但让它在复杂开放世界里推理、规划、行动仍难。本文提出轻量、开源的人形世界模型：以人形控制输入为条件，预测未来的第一视角视频。作者训练两类生成模型——掩码 Transformer（Masked Transformers）与流匹配（Flow-Matching）——于 100 小时演示数据；并通过参数共享技术，在性能与视觉保真几乎无损的前提下把模型缩小 33–53%，使其能部署在1–2 张 GPU 的有限算力上，面向学术与小实验室。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| World Model | 世界模型，预测未来观测 |
| Egocentric Video | 第一视角视频 |
| Masked Transformer | 掩码 Transformer 生成模型 |
| Flow-Matching | 流匹配生成模型 |
| Parameter Sharing | 参数共享，压缩模型 |
| Foundation Model | 基础模型 |

## 为什么重要

- **世界模型让人形"想象后果"**，是规划与数据增广的有力工具；
- **轻量化 + 开源**降低门槛，惠及算力受限的研究者；
- **第一视角条件预测**与 ZeroWBC/EgoHumanoid 的 egocentric 路线呼应；
- 流匹配/掩码 Transformer 是当前生成式世界模型的主流选择。

## 流程总览

```mermaid
flowchart TD
    A["过去帧 v_p + 过去动作 a_p + 未来动作 a_f"] --> B["VAE 编码到压缩潜空间<br/>Masked-HWM: VQ-VAE 离散 token / Flow-HWM: 连续 VAE"]
    B --> C["Tokenization<br/>视频 token 与动作 MLP 嵌入到同一 h 维"]
    C --> D["四路 token 流<br/>v_p / v_f / a_p / a_f"]
    D --> E["d 层 Transformer block<br/>Base / 参数共享 / Split Attention 变体"]
    E --> F{"生成范式"}
    F -->|Masked-HWM| G["MVM: 未来 token 全 mask<br/>逐潜帧 K 步并行迭代重预测<br/>训练用交叉熵"]
    F -->|Flow-HWM| H["Flow Matching: 预测速度场<br/>高斯噪声经 Euler ODE 积分<br/>训练用 MSE + 无分类器引导"]
    G --> I["VAE 解码为未来 RGB 帧 v_f"]
    H --> I
```

图依据：论文 §2.1 Formulation、§2.2 Masked Video Modelling、§2.3 Flow Matching、§2.4 Transformer Block Design / Fig.2–3。

## 核心机制

1. **轻量开源人形世界模型**：控制条件的第一视角视频预测；
2. **两类生成架构**：掩码 Transformer 与流匹配，100h 训练；
3. **参数共享轻量化**：缩小 33–53%、性能几乎无损；
4. **低算力可部署**：1–2 GPU，面向学术/小实验室。

方法拆解（深读笔记小节）：控制条件的第一视角视频预测；两类生成架构；参数共享做轻量化；🧭 整体流程（mermaid）。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

人形要在**开放世界**推理/规划/行动，世界模型有用但： - 大模型**算力门槛高**，小实验室难用； - 缺**轻量、开源**、以**控制输入为条件**的人形世界模型。

论文要：一个**轻量、可在 1–2 GPU 上跑**的开源人形世界模型。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 11_Simulation_Benchmark |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/Humanoid_World_Models__Open_World_Foundation_Models_for_Humanoid_Robotics/Humanoid_World_Models__Open_World_Foundation_Models_for_Humanoid_Robotics.html> |
| arXiv | <https://arxiv.org/abs/2506.01182> |
| 作者 | Muhammad Qasim Ali、Aditya Sridhar、Shahbuland Matiana、Alex Wong、Mohammad Al-Sharman |
| 发表 | 2025 年 6 月 |
| 笔记阅读日期 | 2026-06-21 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**这篇的取舍很明确：不追生成保真的上限，而是把「以控制输入为条件的人形世界模型」压到 1–2 张 GPU 能跑，把开放世界预测的门槛降给学术与小实验室。**

- 关键数字是参数共享带来的 **33–53% 体积缩减**，且性能与视觉保真几乎无损——这是"可用性"层面的贡献，不是能力上限的突破。
- 两条生成路线并行验证：**掩码 Transformer** 与**流匹配**，同在 100 小时演示数据上训练，覆盖了当前生成式世界模型的两种主流选择。
- 模型输出是以控制输入为条件的**第一视角未来视频**，因此它服务的是"想象后果"式的规划与数据增广，而不是直接充当控制器。
- 适用边界由轻量化本身划定：面向算力受限的研究场景，不应期待它在开放世界覆盖上与更大规模模型等价。
- 与本页提到的 ZeroWBC / EgoHumanoid 的 egocentric 路线呼应，共享"第一视角"这一条件输入形式。

## 与其他工作对比

- 与 [paper-notebook-category-11-simulation-benchmark](../overview/paper-notebook-category-11-simulation-benchmark.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类父节点：[paper-notebook-category-11-simulation-benchmark](../overview/paper-notebook-category-11-simulation-benchmark.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：了解世界预测与动作生成。
- [视觉表征学习](../methods/visual-representation-learning.md)：对照图像特征与下游视觉任务。

## 参考来源

- [humanoid_pnb_humanoid-world-models.md](../../sources/papers/humanoid_pnb_humanoid-world-models.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/Humanoid_World_Models__Open_World_Foundation_Models_for_Humanoid_Robotics/Humanoid_World_Models__Open_World_Foundation_Models_for_Humanoid_Robotics.html>
- 论文：<https://arxiv.org/abs/2506.01182>
- [arXiv PDF](https://arxiv.org/pdf/2506.01182)：已通读方法部分（实验与附录以略读为准）：§2.1–2.4（Formulation、Masked Video Modelling、Flow Matching、Transformer Block Design）

## 推荐继续阅读

- [机器人论文阅读笔记：Humanoid World Models](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/Humanoid_World_Models__Open_World_Foundation_Models_for_Humanoid_Robotics/Humanoid_World_Models__Open_World_Foundation_Models_for_Humanoid_Robotics.html)

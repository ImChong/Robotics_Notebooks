---
type: entity
tags:
  - vlm
  - embodied-reasoning
  - ai2
  - open-source
status: complete
updated: 2026-12-10
related:
  - ./paper-molmoact2.md
  - ./molmo2-vlm.md
  - ./paper-lightnav-0.md
  - ./lightnav-er.md
  - ../overview/spatial-reasoning-benchmarks-technology-map.md
sources:
  - ../../sources/papers/molmoact2_arxiv_2605_02881.md
  - ../../sources/sites/allenai-molmoact2.md
  - ../../sources/papers/molmo_er_molmoact2_2026.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "Molmo2-ER：Ai2 具身推理 VLM 骨干；MolmoAct2 的动作 reasoning 底座；ER 数据集已开源。"
original: ../../sources/papers/molmoact2_arxiv_2605_02881.md
---

# Molmo2-ER（MolmoER）

**Molmo2-ER**（**MolmoER**）是 **Ai2** 为 [MolmoAct2](./paper-molmoact2.md) 提供的 **具身推理（Embodied Reasoning）** 视觉-语言骨干：在通用 VLM 能力之上 mid-training 空间/指代/ER benchmark，再接入 flow-matching 动作专家。

## 一句话定义

**Molmo2-ER 是 MolmoAct2 的「先理解再动手」大脑——LightNav-ER 路线的开源对照。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ER | Embodied Reasoning | 具身推理 mid-training |
| VLM | Vision-Language Model | 视觉-语言骨干 |
| VLA | Vision-Language-Action | MolmoAct2 完整栈含动作头 |

## 为什么重要

- **LightNav 对照：** [LightNav-0](./paper-lightnav-0.md) 博客将 MolmoER / Gemini Robotics-ER 列为「先 ER 再 SFT」行业平行实现。
- **数据开源：** HF **Molmo2-ER datasets** 与 MolmoAct2 同步发布。
- **与 Molmo2 VLM 分工：** [Molmo2](./molmo2-vlm.md) 偏通用 VLM/grounding；Molmo2-ER 面向机器人 ER mid-training。

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | Allen Institute for AI（Ai2） |
| **下游** | [MolmoAct2](./paper-molmoact2.md) action expert |
| **开源** | **已开源** ER 数据集；权重随 MolmoAct2 HF collections |

## 机制与架构图

```mermaid
flowchart LR
    VLM["通用 VLM 视觉-语言能力底座 (Molmo2)"] --> Mid["ER Mid-training (空间 / 指代 / ER benchmark + 开源 Molmo2-ER 数据集)"]
    Mid --> Backbone["Molmo2-ER 具身推理骨干"]
    Backbone --> Expert["MolmoAct2 Flow-Matching 动作专家 (动作 SFT / post-training)"]
```

## 核心机制

Molmo2-ER：Ai2 具身推理 VLM 骨干；MolmoAct2 的动作 reasoning 底座；ER 数据集已开源。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 结论

**读 MolmoAct2 应把 Molmo2-ER 当作独立 ER 层——不是普通 Molmo2 微调别名。**

- ER mid-training 与动作 SFT/post-training 分阶段
- 与 LightNav-ER 八项 benchmark 可对照读空间能力来源
- 开源 ER 数据支持复现 ablation

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [MolmoAct2](./paper-molmoact2.md)
- [Molmo2 VLM](./molmo2-vlm.md)
- [LightNav-ER](./lightnav-er.md)
- [Gemini Robotics ER](./gemini-robotics.md)

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：了解采集、同步与数据质量检查。
- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：对照运行时接口、延迟与资源。

## 参考来源

- [molmoact2_arxiv_2605_02881.md](../../sources/papers/molmoact2_arxiv_2605_02881.md)
- [allenai-molmoact2.md](../../sources/sites/allenai-molmoact2.md)
- [molmo_er_molmoact2_2026.md](../../sources/papers/molmo_er_molmoact2_2026.md)

## 推荐继续阅读

- [MolmoAct2 博客](https://allenai.org/blog/molmoact2)
- [HF Molmo2-ER datasets](https://huggingface.co/collections/allenai/molmo2-er-datasets-69f8d605d92d46a5fc24ced2)

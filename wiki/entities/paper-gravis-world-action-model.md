---
type: entity
project_id: gravis-world-action-model
tags: [paper, world-action-model, pretraining, manipulation]
status: complete
updated: 2026-12-10
arxiv: "2611.40617"
summary: "先从真实交互视频学习物理视觉先验，再用统一动作和显式形态条件对齐人体、机器人与便携示教数据。"
original: ../../sources/papers/gravis_world_action_model_arxiv_2611_40617.md
sources:
  - ../../sources/papers/gravis_world_action_model_arxiv_2611_40617.md
related:
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ./paper-fast-wam.md
---

# Gravis：面向世界动作模型的具身原生预训练 | Gravis: Embodied-Native Pretraining for Generalizable World Action Models

## 一句话定义

先从真实交互视频学习物理视觉先验，再用统一动作和显式形态条件对齐人体、机器人与便携示教数据。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| WAM | World Action Model | 视频和动作联合建模 |
| EEF | End Effector | 动作表示的末端执行器 |
| UMI | Universal Manipulation Interface | 可加入混合预训练的便携示教接口 |

## 为什么重要

Gravis-Video 渐进加入具身数据并建模多视角交互；Gravis-WAM 用统一末端动作、相机/形态条件与深度空间上下文，将异构数据转成共享视频与动作目标，推理可按任务设置只更新动作。

## 核心机制与流程

```mermaid
flowchart LR
    A["真实视频与具身示范"]
    B["Gravis-Video 学习交互先验"]
    C["多视角与动作对齐"]
    D["Gravis-WAM 生成动作"]
    A --> B --> C --> D
```

## 工程实践

记录相机视角、动作掩码、形态标签、训练数据重叠和推理去噪设置；真机对比需区分直接部署和新增 310 条示范后的联合后训练。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

RoboTwin 清洁训练后 Clean 87.08%、Random 63.40%；混合训练后均值 94.22%。真机四项直接部署任务的均权成功率为 80.42%，其中耳机悬挂在预训练语料中，不是所有任务完全未见。

## 与其他工作对比

[对照：Fast-WAM](paper-fast-wam.md)。Fast-WAM 是文中使用通用视频骨干的外部比较之一；作者更可控的证据是固定同一骨干后移除具身预训练，随机环境成功率从 63.40% 到 48.92%。外部对比不保证同一架构或数据。

## 结论

两阶段预训练最有说服力的是相同骨干下随机环境的消融。选型时还应核验摄像头布局与训练数据重叠，避免将直接部署误当作全部未见。

## 局限与风险

预训练数据规模不同，不能将全部收益仅归于网络结构。未核验对应正式代码或权重发布，不把基线仓库视作本模型实现。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [视觉语言动作模型](../methods/vla.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/gravis_world_action_model_arxiv_2611_40617.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.40617v1) · [PDF](https://arxiv.org/pdf/2611.40617v1) · [原文 HTML](https://arxiv.org/html/2611.40617v1)

## 推荐继续阅读

- [Fast-WAM](paper-fast-wam.md)

---
type: entity
project_id: vimrobo
arxiv: "2611.37268"
code: https://github.com/AtomRecur/VimRobo
project: https://atomrecur.github.io/VimRobo/
status: complete
updated: 2026-12-02
tags: [paper, spatial-memory, multimodal, agent]
summary: "以视觉和运动索引保留长时录制，在回答时按空间或时间锚重排证据并动态构造场景关系。"
original:
  - ../../sources/papers/vimrobo_arxiv_2611_37268.md
sources:
  - ../../sources/papers/vimrobo_arxiv_2611_37268.md
related:
  - ../methods/agent-planning-feedback.md
  - ../methods/robot-agent-harness.md
  - ../tasks/vision-language-navigation.md
  - ./paper-embodiedbrain-3d-visual-harness.md
---

# VimRobo：从长时具身经历重建时空关系 | VimRobo: Empowering Spatio-Temporal Reasoning over Long-Horizon Embodied Experience via In-Context Scene Relation Reconstruction

## 一句话定义

以视觉和运动索引保留长时录制，在回答时按空间或时间锚重排证据并动态构造场景关系。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RAG | Retrieval-Augmented Generation | 通过检索把证据加入模型上下文 |
| SFT | Supervised Fine-Tuning | 监督策略训练 |
| RL | Reinforcement Learning | 优化多步检索推理 |

## 为什么重要

把图像片段、位置、朝向和时间入索引，用路径片段、转向和经过时间描述运动；语义检索后按位置或时刻重排，并允许复查画面。用合成问答和强化学习优化检索及回答流程。

## 核心机制与流程

```mermaid
flowchart LR
    A["视觉和运动记录"]
    B["建立时空索引"]
    C["语义搜索与锚点重排"]
    D["核验证据并回答"]
    A --> B --> C --> D
```

## 源码运行时序图

按 [固定提交的入口](https://github.com/AtomRecur/VimRobo/blob/6776af04d0ccf13eafdb7eb7be1c5e04cc8be075/inference/runtime.py) 和公开运行文档核对；未运行整套评测。

```mermaid
sequenceDiagram
    participant U as 操作者
    participant C as vimrobo-ask
    participant E as EvaluationRunner
    U->>C: 选择样例或评测配置
    C->>C: 加载索引与问题并准备时间范围
    C->>E: 传入当前运行配置
    E-->>C: VimRAGAgent 调用目标、位置或时间检索
    C-->>U: 把检索证据整理进上下文并输出回答
```

## 实验与评测

RoboMemBench 表 6 中从 SFT 到 SFT 加 RL，描述准确率 65.2% → 70.4%，空间严格阈值 12.5% → 18.8%，时间严格阈值 32.2% → 47.5%；阈值分别为 1 米和 5 秒，不能与宽松阈值混算。

## 与其他工作对比

[对照：EmbodiedBrain（3D Visual Harness）](paper-embodiedbrain-3d-visual-harness.md)。EmbodiedBrain 让机器人基于在线更新的地图执行导航动作；VimRobo 的核心是对记录中的证据反复检索并回答问题，不是运动控制或地图闭环成功率。

## 工程实践

固定录制、查询锚点和阈值，分别测证据命中与命中后的答案正确率；遇到长轨迹先检查时间戳、位姿和相似地点混淆。

## 局限与风险

公开的是记忆建库、推理和示例，不能据此声称训练全流程可复现。使用公开代码需要匹配索引中的嵌入模型；本文结果不是部署成功率。

## 结论

重用长时录制时，先检验时空锚能否找到正确证据，再验证模型能否基于命中的证据作答；两项不要混成一个指标。

## 关联页面

- [智能体规划与反馈](../methods/agent-planning-feedback.md)
- [机器人智能体框架](../methods/robot-agent-harness.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)

## 参考来源

- [原文与核对归档](../../sources/papers/vimrobo_arxiv_2611_37268.md)
- [arXiv 摘要](https://arxiv.org/abs/2611.37268v1) · [PDF](https://arxiv.org/pdf/2611.37268v1) · [原文 HTML](https://arxiv.org/html/2611.37268v1) · [项目主页](https://atomrecur.github.io/VimRobo/) · [作者源码](https://github.com/AtomRecur/VimRobo)

## 推荐继续阅读

- [EmbodiedBrain（3D Visual Harness）](paper-embodiedbrain-3d-visual-harness.md)

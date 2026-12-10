---
type: entity
tags:
  - multimodal
  - vlm
  - vision-language
  - deep-learning
  - foundation-model
status: complete
updated: 2026-12-10
summary: "InstructBLIP 在 BLIP-2 上做视觉指令调优：用指令感知 Q-Former 抽取与任务相关的视觉特征，提升零样本与指令跟随。"
related:
  - ../concepts/multimodality-basics.md
  - ../overview/multimodal-llm-development.md
  - ../entities/transformer-cv-curriculum.md
sources:
  - ../../sources/papers/instructblip_arxiv_2305_06500.md
  - ../../sources/courses/transformer_cv_applications_syllabus.md
original: ../../sources/papers/instructblip_arxiv_2305_06500.md
---

# InstructBLIP

## 一句话定义

InstructBLIP 在 BLIP-2 上做视觉指令调优：用指令感知 Q-Former 抽取与任务相关的视觉特征，提升零样本与指令跟随。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| InstructBLIP | InstructBLIP | 指令调优的 BLIP-2 |
| Q-Former | Querying Transformer | 指令条件化视觉查询 |
| IT | Instruction Tuning | 指令微调 |
| VQA | Visual Question Answering | 评测 |
| LLM | Large Language Model | 冻结或轻触语言塔 |

## 为什么重要

- 课程第 5–6 章多模态主线节点；与机器人 VLM/VLA 选型直接相关。
- 理解其输入输出接口，才能正确接到检测、分割或策略模块。

## 核心原理

把指令文本送入 Q-Former，使抽取的视觉 token 更贴合问题，再交给 LLM 生成答案。

```mermaid
flowchart LR
  IMG["视觉输入"] --> ENC["视觉编码/桥接"] --> LLM["语言侧/头"] --> OUT["文本/掩码/分数"]
  TXT["文本/指令"] --> LLM
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as run_scripts/ (InstructBLIP YAML)
    participant T as train.py / lavis/
    participant Q as Instruction-aware Q-Former + Vicuna/FlanT5
    participant E as evaluate.py
    C->>T: 解析视觉指令微调数据集与 Q-Former + LLM 组合任务配置
    T->>Q: 将用户指令文本同步输入 Q-Former 与语言模型，抽取任务聚焦视觉特征
    Q-->>E: 在多视觉问答基准执行零样本或指令跟随评测
```
上述时序依据 `salesforce/LAVIS` 官方仓库 `train.py`、`evaluate.py`、`run_scripts/` 与 `lavis/` 核心结构。

## 工程实践

| 项 | 建议 |
|----|------|
| 权重 | 优先官方或 Hugging Face 发布 |
| 微调 | 指令数据质量优先；可用 LoRA |
| 机器人 | 明确延迟预算；重模型可云端核验 |

## 局限与风险

幻觉、错误 grounding、许可与安全过滤必须单独评估；开源状态以项目页为准，部署前核查权重协议。

## 关联页面

- [多模态基础](../concepts/multimodality-basics.md)
- [多模态 LLM 路线](../overview/multimodal-llm-development.md)
- [BLIP-2](./paper-blip2.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：通过指令感知 Q-Former 从冻结视觉编码器中提取与当前任务指令相关的视觉表征。
- [VLA（Vision-Language-Action）](../methods/vla.md)：作为经典视觉-语言多模态桥接架构，为理解 VLM 到 VLA 策略接口的演进提供基础对照。

## 参考来源

- [instructblip_arxiv_2305_06500](../../sources/papers/instructblip_arxiv_2305_06500.md)
- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [论文 / 项目](https://arxiv.org/abs/2305.06500)

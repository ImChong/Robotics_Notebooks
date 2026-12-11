---
type: entity
tags:
  - multimodal
  - vlm
  - vision-language
  - deep-learning
  - foundation-model
status: complete
updated: 2026-12-11
summary: "Sa2VA（arXiv:2501.04001）将 SAM 2 与 LLaVA 类 MLLM 结合，用 SEG token 驱动掩码，统一图像/视频指称分割与 grounded 对话。"
related:
  - ../concepts/multimodality-basics.md
  - ../overview/multimodal-llm-development.md
  - ./transformer-cv-curriculum.md
  - ./lisa.md
  - ./paper-sam2.md
  - ./paper-llava.md
original:
  - ../../sources/papers/sa2va_arxiv_2501_04001.md
sources:
  - ../../sources/courses/transformer_cv_applications_syllabus.md
---

# Sa2VA

## 一句话定义

**Sa2VA**（*Marrying SAM2 with LLaVA*，[arXiv:2501.04001](https://arxiv.org/abs/2501.04001)）把 **SAM 2** 的掩码解码与 **MLLM** 对话能力接到同一 token 空间：模型输出 `[SEG]` 等指令 token，投影到 SAM 2 提示空间生成图像/视频掩码，并支持指称分割与 grounded 对话。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sa2VA | Sa2VA | 分割增强的视觉助理族 |
| VLM | Vision-Language Model | 语言交互底座 |
| Grounding | Visual Grounding | 语言到区域/掩码 |
| VOS | Video Object Segmentation | 视频对象分割相关 |
| Embodied | Embodied AI | 具身应用语境 |

## 为什么重要

- 课程第 5–6 章多模态主线节点；与机器人 VLM/VLA 选型直接相关。
- 理解其输入输出接口，才能正确接到检测、分割或策略模块。

## 核心原理

在 MLLM 上强化掩码/轨迹级接地能力，使语言指令可落到像素或时序对象，便于操作与导航。

```mermaid
flowchart LR
  IMG["视觉输入"] --> ENC["视觉编码/桥接"] --> LLM["语言侧/头"] --> OUT["文本/掩码/分数"]
  TXT["文本/指令"] --> LLM
```

## 工程实践

| 项 | 建议 |
|----|------|
| 权重 | 优先官方或 Hugging Face 发布 |
| 微调 | 指令数据质量优先；可用 LoRA |
| 机器人 | 明确延迟预算；重模型可云端核验 |

### 源码运行时序图

对应官方仓库 [`Bytedance/Sa2VA@c2c28a6`](https://github.com/Bytedance/Sa2VA/tree/c2c28a6)（交互演示入口 `projects/sa2va/demo/demo.py`、配置 `projects/sa2va/configs/` 与全量评估 `projects/sa2va/evaluation/run_all_evals.py`）。以下按核对源码展示 MLLM + SAM2 联合掩码生成链路：

```mermaid
sequenceDiagram
    autonumber
    actor CLI as "projects/sa2va/demo/demo.py / run_all_evals.py"
    participant MLLM as "AutoModelForCausalLM (QwenVL / InternVL)"
    participant Tok as "Tokenizer ([SEG] 指令 token)"
    participant SAM as "SAM2 解码器模块"

    CLI->>MLLM: 输入图像/视频帧序列与指代文本提示
    MLLM->>Tok: 自回归生成语言回应并在指代位置输出特殊 [SEG] 隐状态
    Tok->>SAM: 将 [SEG] 隐向量映射为空间提示并解码逐帧像素级分割掩码
    SAM-->>CLI: 输出联合视觉问答文本与图像/视频分割结果
```

## 局限与风险

幻觉、错误 grounding、许可与安全过滤必须单独评估；开源状态以项目页为准，部署前核查权重协议。

## 关联页面

- [WeVisOne-VL](./paper-wevisone-vl.md)：统一目标与像素感知的另一种实现。

- [多模态基础](../concepts/multimodality-basics.md)
- [多模态 LLM 路线](../overview/multimodal-llm-development.md)
- [BLIP-2](./paper-blip2.md)
- [Transformer CV 课程策展](../entities/transformer-cv-curriculum.md)
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：Sa2VA 将 MLLM 对话与 SAM 2 掩码解码接在同一空间，使机器人视觉感知模块能够依据语言指令输出像素与时序分割。
- [Visual Representation Learning · 视觉表征学习](../methods/visual-representation-learning.md)：该模型将多模态视觉表征与分割提示空间对齐，支持开放场景下的视觉接地与指称对象理解。

## 参考来源

- [Transformer 视觉应用课程大纲](../../sources/courses/transformer_cv_applications_syllabus.md)

## 推荐继续阅读

- [Sa2VA arXiv:2501.04001](https://arxiv.org/abs/2501.04001)
- [Sa2VA 项目页](https://lxtgh.github.io/project/sa2va/)

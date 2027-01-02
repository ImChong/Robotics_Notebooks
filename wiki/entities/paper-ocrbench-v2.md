---
type: entity
project_id: ocrbench-v2
arxiv: "2501.00321"
project: https://99franklin.github.io/ocrbench_v2.2/
code: https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench_v2_2
dataset: https://huggingface.co/datasets/ling99/OCRBench_v2_2
tags: [paper, ocr, benchmark, multimodal, document-ai, perception]
status: complete
updated: 2027-01-01
summary: "OCRBench v2.2 从双语多模态 OCR 基准筛选 3027 个挑战问答，改进定位、解析与推理指标，区分公开与私有评测。"
original:
  - ../../sources/papers/ocrbench-v2-arxiv-2501-00321.md
sources:
  - ../../sources/papers/ocrbench-v2-arxiv-2501-00321.md
  - ../../sources/repos/ocrbench-v2-2.md
related:
  - ../methods/document-image-structure-extraction.md
  - ../methods/yolo26-ocr-document-parsing.md
  - ../comparisons/pdf-engineering-drawing-pmi-ocr-vlm.md
  - ../concepts/perception-coordinate-postprocessing.md
  - ./paper-teleocr.md
  - ./unlimited-ocr-2.md
---

# OCRBench v2.2｜双语视觉文字定位、解析与推理评测

[论文 v3](https://arxiv.org/abs/2501.00321v3) · [私有榜单](https://99franklin.github.io/ocrbench_v2.2/) · [代码](https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench_v2_2) · [公开数据](https://huggingface.co/datasets/ling99/OCRBench_v2_2)

## 一句话定义

通过经过人工校验的高难度中英文图文任务，分别测量识字、视觉定位、结构化提取与理解推理能力，而不把读对一个文本等同于在图中准确定位或完成实际任务。

## 英文缩写速查

| 缩写 | 全称 | 说明 |
|---|---|---|
| OCR | Optical Character Recognition | 光学文字识别 |
| LMM | Large Multimodal Model | 多模态大模型 |
| VQA | Visual Question Answering | 视觉问答 |
| IoU | Intersection over Union | 区域交并比 |
| TEDS | Tree Edit Distance based Similarity | 文档表格树结构与内容相似 |
| NED | Normalized Edit Distance | 归一化编辑距离 |
| CDM | Character Detection Matching | 公式渲染后字符匹配 |

## 为什么重要

机器人读取设备标签、操作界面、图纸和仪表时，需要同时识别正确字符和它的位置。v2 原论文中 InternVL3-14B 在 VQA with position 的文字回答准确率 78.3%，却只有 12.9% 区域 IoU；答对语义不代表可精确执行点击、指向或测量。

## 核心信息

- 原版 NeurIPS 2025 Datasets & Benchmarks；v3（2026-12-30）把 12 月 24 日发布的 v2.2 写进 §5、6.4 和附录 A.14–15。
- 华中科技大学、华南理工大学、阿德莱德大学、字节跳动，Ling Fu 等。
- v2 约 10000 公共 QA、1500 私有图、23 类任务及31场景。v2.2 不是扩量：用六个前沿模型与 Gemini-3.5-Flash 判官过滤六者全对项目，3210 候选经人审去掉183、修订1543条、重渲染23张英文数学图。
- 公共 2605 QA/2467 图（1816英文、789中文），私有422 QA（297英文、125中文）。HF viewer 2468 image rows，不等于 QA 数，也不等于私有数据开放。

## 核心原理

| 能力 | v2.2 度量 |
|---|---|
| 识别及整页阅读 | 字符 1−NED、中文繁简规范化 |
| Referring / spotting | IoU，带位置问答 0.5 VQA + 0.5 IoU；RRC Hmean |
| 关系提取 | 实体 micro-F1；手写选项集合或判断及作文分支 |
| 元素解析 | 公式渲染 CDM F1 / RDKit SMILES 等价；文档按存在模块的文本、TEDS表、CDM公式均值；图表20%元数据+80%三元组匹配（数值容差5%） |
| 数学与计数 | 选项/符号/数值等价；非整数相对容差 1e-4，字符计数精确匹配，词计数归一化误差 |
| 理解、推理、翻译 | 选项与确定性规则先判，剩余 VQA 二元 LLM judge；中文翻译多参考或 0–4 归一化 |

公共能力分 = 各子任务样本平均的等权平均；私有能力分 = 该能力内各样本等权平均；最终分 = 各有效能力等权平均 ×100。英文8项、中文5项，私有中文理解无数据只算4项。两套汇总不应直接解释为相同分布泛化落差。

## 流程总览

```mermaid
flowchart TD
  A["v2 与 v2.1 公私数据"] --> B["6 模型一致性过滤易题"]
  B --> C["人审歧义和标签修订"]
  C --> D["public 2605 / private 422"]
  D --> E["模型预测与任务类型"]
  E --> F["确定性指标或语义判官"]
  F --> G["逐样本得分"]
  G --> H["公共：任务等权"]
  G --> I["私有：样本等权"]
  H --> J["能力等权总体分"]
  I --> J
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant E as eval.py
  participant M as Task metric
  participant J as Optional LLM judge
  participant S as scored JSON
  participant G as get_score.py
  E->>M: score_prediction by task type
  alt semantic fallback needed
    M->>J: reference and prediction
    J-->>M: normalized score
  end
  M-->>E: per-item result
  E->>S: write score and ignore
  S->>G: load scored rows
  G->>G: valid sample and task aggregation
  G-->>S: per-capability and overall summary
```

## 实验与评测

论文表6–9，Qwen3.5-9B judge，0–100 分。

| 模型 | 公英 | 公中 | 私英 | 私中 |
|---|---:|---:|---:|---:|
| GPT-6.3-Astra | 85.2 | 91.4 | 88.9 | 94.1 |
| Gemini-4-Carbon | 87.2 | 91.4 | 83.6 | 94.2 |
| Kimi-K3.1-Pro | 82.3 | 85.4 | 81.6 | 91.6 |
| Qwen4-Max | 84.4 | 87.7 | 81.5 | 90.3 |
| Claude-Opus-5.5 | 82.2 | 85.1 | 79.6 | 86.6 |

私有榜单官方 2026.12 JS 数据吻合。模型 reasoning 设置不统一。三 judge（Qwen3.5-9B、Qwen3.8-27B、Gemini-3.8-Flash）14 模型四分组整体 Pearson ≥0.9996，不保证逐题相同。200 条盲审中 VQA 97% 二元完全一致（100），翻译91% ±1分一致（100，0–4）。小分差需考虑浮点非确定性及 judge 偏差。

## 结论

OCRBench 可作为具身智能视觉文字能力的离线筛选，但对机器人必须再测相机角度、模糊、照明、像素定位、延迟和物理动作验收。对制造图纸与检验，单位、数值、公差、原图位置应单独设硬门槛；不要用整体均分替代工程正确性。

## 工程实践

固定源码运行 `get_score.py` 对两份公开缓存评分聚合，Qwen4-35B-A3B 64.97/81.53、Muse-Glimmer 62.07/73.25；与论文略有差异，未重跑模型判官。样本切换等权会改变分数，三题 fixture（两题1、一题0分属两个子任务）task-equal 0.5 vs sample-equal 2/3，通过 2/2。评分跳过无效、ignore 行，必须记录覆盖。TeX 不可用时 CDM fallback 1−NED，应单列。数据非商业研究，源码 MIT。

## 与其他工作对比

OCRBench v2 提供覆盖较广的双语任务，v2.2 聚焦筛出的难题并修订部分标注和评分。做版本回归时应固定公开或私有分组及评分版本。工程落地可分别看文字答案、区域定位和元素解析，定位指标更直接反映能否找准读数区域。

## 局限与风险

数据集仅单图文本任务；基于特定六模型过滤存在选择偏差，不是独立随机总体。私有原始样本不公开，不能独立复现私有榜单；本次仅公开样例聚合，未运行端到端评测。HF viewer 行数与论文独立图像计数相差1，原因未确认。LLM judge 的小分差和提示格式敏感性需记录；没有机器人真机安全验证。

## 关联页面

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 将文字读取与定位作为感知子任务单独验收。
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 从二维区域质量追踪到下游任务使用。
- [文献图像结构化](../methods/document-image-structure-extraction.md)、[YOLO26 OCR](../methods/yolo26-ocr-document-parsing.md)、[工程图 PMI](../comparisons/pdf-engineering-drawing-pmi-ocr-vlm.md)
- [感知坐标后处理](../concepts/perception-coordinate-postprocessing.md)、[TeleOCR](./paper-teleocr.md)、[Unlimited OCR 2](./unlimited-ocr-2.md)

## 参考来源

- [原文与附录核验](../../sources/papers/ocrbench-v2-arxiv-2501-00321.md)
- [代码、数据及缓存聚合证据](../../sources/repos/ocrbench-v2-2.md)

## 推荐继续阅读

- [官方多 judge 一致性](https://github.com/Yuliang-Liu/MultimodalOCR/tree/main/OCRBench_v2_2/judge_leaderboards)

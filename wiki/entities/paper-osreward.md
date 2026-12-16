---
type: entity
project_id: osreward
arxiv: "2607.28609"
tags: [paper, language-model, evaluation]
status: complete
updated: 2026-12-15
summary: "用多阶段人工标注给电脑操作轨迹作参照，再分别度量完成判定、困难样本、效率及指令对齐。"
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/embodied-agent-benchmarking.md
sources:
  - ../../sources/repos/os-copilot-osreward.md
  - ../../sources/papers/osreward-arxiv.md

original:
  - ../../sources/papers/osreward-arxiv.md
---

# 跨平台电脑操作裁判评测 | OSReward: Instituting Standardized Evaluation for Cross-Platform Computer-Use Reward Models

## 一句话定义

用多阶段人工标注给电脑操作轨迹作参照，再分别度量完成判定、困难样本、效率及指令对齐。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
| --- | --- | --- |
| CUA | Computer-Using Agent | 执行图形界面任务的智能体 |
| CUA | Computer-Using Agent | 产生任务轨迹的电脑操作代理 |
| VLM | Vision-Language Model | 核对图像和动作的视觉语言裁判 |

## 为什么重要

实际使用时分别看假阳性和假阴性，按平台和任务分层复核，不要只相信单个总准确率。

## 核心机制

平台上的代理先执行经交叉检查的任务，记录图像、动作和文本。经过基础筛查后，每段轨迹由三人独立标注，分歧升级复查。裁判读取轨迹，判断指令要求的状态有没有真正达成。Hard 集对存在分歧的轨迹再次审查；Multi 在验收之上加路径效率及意图一致性两项标注。

```mermaid
flowchart LR
  task["跨平台任务与初始状态"] --> rec["代理执行并记录轨迹"]
  rec --> label["人工独立判定与复审"]
  label --> gold["Full / Hard 二分类金标和 Multi 标注"]
  rec --> judge["视觉语言裁判"]
  judge --> result["与人工标注比较"]
  gold --> result
```

## 实验与评测

- **1,019** 条人审轨迹中，成功 440、失败 579，Hard 有 284 条。Full 和 Hard 的比较要同时看失败类召回和成功类召回。
- 论文评估 27 个裁判，Hard 上总体表现明显下降。典型误判是轨迹文字报告成功，环境证据却显示任务失败。
- OS-Shepherd 的 9B 与 35B-A3B 使用独立训练语料。§6.3 的成本比较取作者的轨迹、模型和计价口径，外测 §7 是与各基准验证器的一致率。

## 与其他工作对比

- **vs 27 个现有视觉语言裁判模型（Full vs Hard）**：在统一的 1,019 条人审轨迹上横评 27 个裁判，表明仅看 Full 总准确率会掩盖裁判在 284 条分歧 Hard 样本上的过度乐观与失败类漏判。
- **vs 外部 CUA 基准自带验证器（§7）**：通过外测对比模型裁判与各基准内置验证器的一致率，区分环境真实状态达成与轨迹文本自述成功。
- **vs OS-Shepherd 9B / 35B-A3B 与成本基线（§6.3）**：在固定轨迹、截图窗口与计价口径下比较不同参数规模裁判的准确率–成本取舍。

## 结论

OSReward 使裁判对已完成任务的过度乐观可以单独量化，避免在代理总成功率里看不到误判来源。

- 汇报 Full 与 Hard 两套结果，以及成功和失败类别各自的召回。
- 优先用实际环境状态或可回放证据核对裁判判为成功的轨迹。
- 吞吐与成本对同一轨迹、截图设置和模型版本计量。Multi 的效率与意图评分需要另外评估。

## 源码运行时序图

官方项目页发布数据、权重与 [参考评测器](../../sources/repos/os-copilot-osreward.md)。以下时序按 `eval_pipeline/run_judge.py` 的 Full / Hard 路径。

```mermaid
sequenceDiagram
  participant U as 评测者
  participant M as run_judge.py
  participant D as 轨迹索引与 Parquet
  participant J as 多模态模型接口
  participant R as JSONL 与报告
  U->>M: 选择 Full 或 Hard 与模型
  M->>D: discover_hf_dataset_traces
  loop 缺少结果的轨迹
    M->>D: 加载所选截图与轨迹
    M->>M: build_messages
    M->>J: call_judge_api
    J-->>M: 裁判输出
    M->>R: 抽取二分类标签并写结果
  end
  M->>R: compute_metrics 和报告
```

## 工程实践与局限

评判前固定截图窗口和轨迹协议。长轨迹、不可目视的目标状态、跨平台任务定义与外部验证器噪声都会影响解释。项目参考评测脚本的这一路径仅汇报二分类。

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [官方实现静态核对](../../sources/repos/os-copilot-osreward.md)

- [论文与核对记录](../../sources/papers/osreward-arxiv.md)

## 推荐继续阅读

- [论文原文](https://arxiv.org/abs/2607.28609)

---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2026-12-08
arxiv: "2503.19786"
venue: "2025"
summary: "Gemma 3 的文本与图文模型、混合注意力、视觉编码和部署边界；属于上游模型组件，不是机器人控制策略。"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/gemma-3-v1-primary-audit.md
sources:
  - ../../sources/papers/gemma-3-v1-primary-audit.md
  - ../../sources/papers/rcl_awesome_wam_2503_19786_gemma-3-technical-report.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
---

# Gemma 3 Technical Report

**Gemma 3 Technical Report** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 073/564** 篇，分组 **Components of WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- RCL Awesome WAM 清单收录（Components of WAMs）；细节以原文 PDF / 项目页为准。
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  IMG["图像输入"] --> PS["Pan & Scan：必要时切成等大的非重叠 crop 并缩放到 896×896，仅推理时使用，可关闭"]
  PS --> SIG["SigLIP 视觉编码器 400M 变体：896×896 输入，训练中冻结，4B / 12B / 27B 共享"]
  SIG --> VT["视觉嵌入压缩为固定 256 个向量，作为软 token"]
  TXT["文本 token"] --> LM["Gemma 3 解码器 Transformer：GQA + QK-norm，局部滑窗与全局注意力按 5:1 交错"]
  VT --> LM
  LM --> PRE["预训练：知识蒸馏，每 token 采样 256 个 logits；先用 32K 序列，末段扩展到 128K"]
  PRE --> IT["指令微调：从大型 IT 教师蒸馏 + RL 微调（BOND / WARM / WARP 的改进版）"]
  IT --> QAT["量化感知训练 QAT：约 5000 步，以未量化 checkpoint 的概率为目标，产出 int4 / 分块 int4 / SFP8 版本"]
```

图依据：论文 §1、§2.1–§2.3、§3、§5.3–§5.5。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 073/564 |
| 分组 | Components of WAMs |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2503.19786> |
| 子类 / 象限 | Language & vision-language backbones · 语言与VLM Backbone · 不适用 |

## 核心机制（归纳）

图文变体共享冻结的 SigLIP 视觉编码器，单张常规输入压缩为 256 个视觉 token，再被放进解码器上下文。局部滑窗和全局注意力按 5:1 交错。

## 评测与指标

1B 为 32K 文本上下文，4B/12B/27B 为 128K 图文变体。附表 15 中 27B IT 的 RULER 128K 分数为 66.0，27B PT 为 72.9；这衡量上下文检索，不是动作执行。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Components of WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

Gemma 3 可作为图文理解与任务编排骨干；实际控制需要动作生成、规划与反馈链，不能从语言榜单推断。

## 常见误区

128K 是支持的上下文上限，不保证等长文本中的鲁棒检索。

## 工程实践

选择 1B 或多模态变体前先核对输入模态、上下文上限与视觉 token 预算。长图像可测试 Pan & Scan；图块更多时要同时记录额外开销。可先对同一检查点做端侧延迟和长文本验证，再接入机器人上层。

## 局限

技术报告评测是语言、视觉与上下文任务：Gemma 3 不直接输出机器人关节动作，报告不证明闭环操作性能或真机部署安全。

## 源码运行时序图

不适用：本页为 RCL Awesome World-Action Models 清单论文索引节点（Gemma 3 官方技术报告）；推理集成详见模型官方仓库或对应深读实体页。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [固定版本与原文核对记录](../../sources/papers/gemma-3-v1-primary-audit.md)

- [`sources/papers/rcl_awesome_wam_2503_19786_gemma-3-technical-report.md`](../../sources/papers/rcl_awesome_wam_2503_19786_gemma-3-technical-report.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2503.19786>

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2503.19786)

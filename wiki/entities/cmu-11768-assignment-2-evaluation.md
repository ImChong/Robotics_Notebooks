---
type: entity
project_id: cmu-11768-assignment-2-evaluation
code: https://github.com/cmu-agents/assignment-2
tags: [course, cmu, ai-agent, evaluation]
status: complete
updated: 2026-12-26
summary: "从真实轨迹判错到 Harbor 可执行评测的教学作业，区分错误族、独立评分、输入扰动与可读性盲区。"
original:
  - ../../sources/repos/cmu-11768-assignment-2.md
sources:
  - ../../sources/repos/cmu-11768-assignment-2.md
related:
  - ../methods/robot-agent-harness.md
  - ./cmu-11768-ai-agents.md
  - ../methods/ai-benchmark-evaluation.md
---

# CMU 11-768 Assignment 2 · 数据可视化智能体评测

## 一句话定义

从真实轨迹判错到 Harbor 可执行评测的教学作业，区分错误族、独立评分、输入扰动与可读性盲区。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCC | Matthews Correlation Coefficient | 二分类相关系数 |
| VLM | Vision-Language Model | 识别图文及错误 |
| PNG | Portable Network Graphics | 提交图像 |
| NOP | No Operation | 空操作对照 |

## 为什么重要

机器人评测与 Agent 评测的共同难题，是结果看似成功而过程或数值不正确。课程用数据可视化构造可执行验证和人类标签互补的练习，可迁移到机器人实验的独立终态及失败分类。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 卡内基梅隆大学（Carnegie Mellon University） |
| 作者 | Andy Liu、Jiarui Liu、Yueqi Song |
| 公开仓库 | [assignment-2](https://github.com/cmu-agents/assignment-2) · [作业指导](https://github.com/cmu-agents/assignment-2/blob/f609e76d2efd302b4b8babee06c5592899010b8b/ASSIGNMENT.md) |
| 评测对象 | 轨迹、图像与任务条件；四族错误；固定 Qwen3-VL-30B-A3B-Instruct-FP8 验证模型 |
| 产物 | 人类标签、错误证据、预测、MCC 报告、Harbor 环境与测试 |

## 流程总览

```mermaid
flowchart LR
  A["任务与数据"] --> B["模型执行后得到轨迹与图"]
  B --> C["人类独立标注错误族"]
  B --> D["VLM validator 输出错误及证据"]
  C --> E["ID 对齐并按错误族计数"]
  D --> E
  E --> F["宏平均 MCC"]
  A --> G["Harbor 环境和参考解"]
  G --> H["Oracle、NOP、错误解"]
  H --> I["可执行测试和误判分析"]
```

四族错误：execution_failure、wrong_data、wrong_chart、hard_to_read。只有人类标签为 execution_failure，才从其他三类分母排除此样本，而非模型预测失败就跳过。四个 MCC 等权；分母为 0 的规定分值 0，另报支持不足。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as "python -m workflow"
  participant L as "workflow/evaluate.py"
  participant P as "validator/prediction.py"
  participant V as "score"
  U->>L: score 命令与 labels/predictions
  L->>L: load_labels, 校验唯一 run ID
  L->>P: PredictionFile.model_validate_json
  P-->>L: 预测与错误证据
  L->>V: ID 集合匹配
  loop 四个错误族
    V->>V: 非空真值 TP TN FP FN 与 MCC
  end
  V-->>U: per-family report / macro_mcc
```

这是给定且可识别的评分路径；另有 `workflow/harbor_rewards.py` 调用 Harbor oracle 与 mutant 检查，`validator/solution.py` 为学生待实现部分。

## 工程实践：验证器不只是检查输出文件

Harbor 官方示例使用虚构 20 行运货账目。正确数据是 558、420、1230、816 kg。验证五层是有效 PNG 和未改输入、重跑画图脚本核对 artist tree、交付图与重绘一致、扰动输入后数据必须变化（420→480）、sidecar 和绘图值一致。

| 反例 | 官方示例报告 |
|---|---|
| 数据计算错误 | 0 |
| 交付图与脚本不一致 | 0 |
| 输出硬编码、不依赖输入 | 0 |
| 数据正确但 2pt 字体不可读 | 1（暴露验证盲区） |

这一设计最值得迁移的一点：在机器人模拟评测中扰动初始物体位姿而不只检查固定终态，确认策略确实依赖输入，而非固定轨迹碰巧成功；对过程约束设独立分数。

## 局限与风险

不将 4 个错误族宏平均 MCC 当作整体可靠性；原文示例报告的奖励未独立复跑。VLM baseline 的长输入处理与缩图可能丢掉可读性信息。共享 verifier 容器不是严格安全隔离证明；无明确 LICENSE，尚无完成的 student validator。

## 关联页面

- [机器人智能体 Harness](../methods/robot-agent-harness.md)

- [CMU 11-768: AI Agents · 卡内基梅隆大学 AI 智能体](./cmu-11768-ai-agents.md)
- [智能体基准评测](../methods/ai-benchmark-evaluation.md)
- 将作业中的流程评分迁移到机器人任务时，可对照过程指标与任务成功率的分工。 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方原始资料核对](../../sources/repos/cmu-11768-assignment-2.md)

## 推荐继续阅读

- [CMU 官方课程](https://www.cmu-agents.com/)
- [固定版本作业](https://github.com/cmu-agents/assignment-2/tree/f609e76d2efd302b4b8babee06c5592899010b8b)

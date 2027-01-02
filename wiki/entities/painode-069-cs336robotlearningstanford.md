---
type: entity
project_id: stanford-cs336-language-modeling
project: https://cs336.stanford.edu/
code: https://github.com/stanford-cs336/lectures
tags: [curated-index, physical-ai, awesome-physical-ai, course, stanford]
status: complete
updated: 2027-01-02
summary: "Stanford CS336 Spring 2026 是从零构建语言模型的课程，包含 19 场授课安排、17 个独立课件入口及五项公开编程作业，覆盖模型、系统、缩放、数据和推理强化学习。"
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/transformer.md
  - ../methods/vla.md
  - ../methods/ai-model-serving-inference.md
  - ../entities/stanford-cs329z-engineering-ai-agents.md
sources:
  - ../../sources/courses/stanford_cs336_language_modeling.md
  - ../../sources/sites/stanford_cs336_language_modeling.md
  - ../../sources/repos/stanford_cs336_lectures.md
  - ../../sources/repos/pai_awesome_course_069_cs-336-robot-learning-stanford.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/courses/stanford_cs336_language_modeling.md
  - ../../sources/sites/stanford_cs336_language_modeling.md
  - ../../sources/repos/stanford_cs336_lectures.md
---

# CS336: Language Modeling from Scratch（斯坦福从零构建语言模型）

**身份订正：** 原第三方 awesome-physical-ai natnew 069/384 条把课程标成 Robot Learning。官方站明确是语言模型课程，不是机器人模仿学习课程；保留旧节点 ID 和清单来源防止断链，不新建重复条目。

## 一句话定义

从分词、Transformer 和优化器开始自己实现一个语言模型，逐步扩展到 GPU 系统、缩放规律、数据治理和推理强化学习。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| BPE | Byte-Pair Encoding | 子词分词 |
| DDP | Distributed Data Parallel | 分布式数据并行 |
| MoE | Mixture of Experts | 混合专家 |
| GRPO | Group Relative Policy Optimization | 组相对策略优化 |
| RLVR | Reinforcement Learning with Verifiable Rewards | 可验证奖励强化学习 |

## 为什么重要

对 VLA/WAM 和 RUA 工程师，价值在于掌握基础模型的计算及训练瓶颈：注意力访存、并行训练、显存预算、数据质量和任务奖励。课程不提供完整机器人策略或真机控制实验，迁移到机器人仍需动作接口、物理闭环和独立评测。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 斯坦福大学（Stanford University） |
| 教师 | Tatsunori Hashimoto、Percy Liang |
| 学期 | Spring 2026，5 units；3 月 30 日至 6 月 3 日 |
| 课表 | 19 场授课（含 2 场客座），17 场有独立课件入口；[逐讲索引](../../sources/courses/stanford_cs336_language_modeling.md#讲次索引) |
| 课程 | [官网](https://cs336.stanford.edu/) · [讲义](https://github.com/stanford-cs336/lectures) · [课程组织](https://github.com/stanford-cs336) |
| 视频 | [官方 YouTube 合集](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)；未核验逐集数量与时长 |

## 核心机制：从模型到训练闭环

| 作业 | 核心实践 | 官方仓库 | 2026 作业手册 |
|---|---|---|---|
| A1 | 从零构建 LM；BPE、Transformer、交叉熵、AdamW、训练与 checkpoint | [代码](https://github.com/stanford-cs336/assignment1-basics) | [PDF](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf)（v26.0.3，47 页） |
| A2 | 性能剖析、激活重计算、Triton FlashAttention-2、DDP、优化器与参数分片 | [代码](https://github.com/stanford-cs336/assignment2-systems) | [PDF](https://github.com/stanford-cs336/assignment2-systems/blob/main/cs336_assignment2_systems.pdf)（v26.1.3，48 页） |
| A3 | 使用等 FLOPs 实验拟合 scaling law；给定预算预测模型规模和超参数 | [代码](https://github.com/stanford-cs336/assignment3-scaling) | [PDF](https://github.com/stanford-cs336/assignment3-scaling/blob/main/cs336_assignment3_scaling.pdf)（v26.0.5，8 页） |
| A4 | Common Crawl HTML 转文本、质量/隐私过滤、MinHash/LSH 去重、训练对照 | [代码](https://github.com/stanford-cs336/assignment4-data) | [PDF](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf)（v26.0.1，16 页） |
| A5 | GSM8K 提示基线、GRPO、奖励与优势归一化、off-policy 重要性加权 | [代码](https://github.com/stanford-cs336/assignment5-alignment) | [PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_alignment.pdf)（v26.0.0，39 页） |

其中 A3 是预算约束下的经验缩放规律拟合；A4 是固定训练条件下比较数据处理选择；A5 基于 OLMo-2-0425-1B 和 GSM8K 进行 reasoning RL 实验。其奖励来自文本答案判定，不等同于机器人任务可验证奖励。

## 机制与架构图

```mermaid
flowchart LR
    A["A1 训练分词器与 Transformer"] --> B["A2 测量并优化训练系统"]
    B --> C["A3 拟合缩放规律"]
    C --> D["A4 数据清洗与去重"]
    D --> E["预训练模型与评估"]
    E --> F["A5 采样回答及奖励"]
    F --> G["GRPO 更新与重新评估"]
    G --> F
```

这是课程实践关系图，不表示五个作业共享同一个 checkpoint。

## 工程实践与源码运行时序图

A1 README 的 `uv run pytest` 从测试调用 `tests/adapters.py`；其 `run_linear`、`run_transformer_lm` 等函数原始状态仍需学生实现。A5 同样使用 `tests/test_grpo.py` 和 adapter（如 `run_get_response_log_probs`、`run_grpo_train_step`）。下面按 A1 实际接口说明自学验证边界：

```mermaid
sequenceDiagram
    participant User as 学习者
    participant UV as uv run pytest
    participant T as tests
    participant Adapter as tests/adapters.py
    participant Impl as 学生实现
    User->>UV: 安装依赖并运行测试
    UV->>T: 收集执行用例
    T->>Adapter: 调用 run_transformer_lm 等接口
    alt 未补齐适配器
        Adapter-->>T: NotImplementedError
    else 学生已完成实现
        Adapter->>Impl: 调用模型或分词函数
        Impl-->>T: 输出供断言比较
    end
    T-->>User: 通过或失败报告
```

建议先在 CPU 做数值单测，再在 GPU 比较吞吐、峰值显存及测量方法。作业 A2 的 FlashAttention-2、A3 的计算预算、A5 的 rollout / reward / update 是后续具身基础模型实践的可迁移工具，不是该课对机器人任务成功率的证据。

## 局限与风险

- 公开学习资源不等于完整答案：A1–A4 根目录为 MIT 许可文本；讲义和 A5 未找到根 LICENSE，不能据公开可读推断商用许可。
- A3 学生训练 API 需学生身份，自学者参考仓库另建训练服务；A4 官方最终训练需要 8 张 B200。不能把这些配置等同于 RTX 3070 8 GB 可完整复现。
- A1 README 残留 2025 标题，PDF 封面已为 2026；A5 官网可选补充旧链接 404，使用 [2026 补充手册](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)。
- 本次通读的是官方课程目录与仓库 README；五份作业手册核对目录、版本及任务要求，不是逐页研读全部课件、五份作业及视频。未运行完整训练或验证教学答案。

## 关联页面

- [Transformer](../concepts/transformer.md) · [VLA](../methods/vla.md) · [模型推理服务](../methods/ai-model-serving-inference.md)
- [模型架构纵深路线（Stage 5）](../../roadmap/depth-model-architecture.md#d12-budget)
- [CS329Z AI 智能体工程](stanford-cs329z-engineering-ai-agents.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) · [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

## 参考来源

- [课程归档与完整课表](../../sources/courses/stanford_cs336_language_modeling.md)
- [站点核对](../../sources/sites/stanford_cs336_language_modeling.md)
- [六个官方仓库核对](../../sources/repos/stanford_cs336_lectures.md)
- [原第三方清单摘录（保留历史）](../../sources/repos/pai_awesome_course_069_cs-336-robot-learning-stanford.md)
- [官方课程主页](https://cs336.stanford.edu/)

## 推荐继续阅读

按 A1 → A2 → A3 的顺序理解模型与性能预算，再按研究方向选 A4 或 A5。视频只作学习补充，代码测试、独立评测与真实设备测量不能省略。

---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, dataset]
status: complete
updated: 2026-12-10
code: https://github.com/google-research/rlds
summary: "Standardized format and tooling for logged trajectories used across robot-learning datasets."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/repos/pai_awesome_dataset_093_rlds.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_dataset_093_rlds.md
---

# RLDS

**RLDS** 收录于 awesome-physical-ai（natnew）**第 093/384** 条，分组 **Datasets**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Standardized format and tooling for logged trajectories used across robot-learning datasets.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| OXE | Open X-Embodiment | 跨本体轨迹语料参照 |
| IL | Imitation Learning | 演示数据驱动的模仿学习 |

## 为什么重要

- Standardized format and tooling for logged trajectories used across robot-learning datasets.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 093/384 |
| 分组 | Datasets |
| 来源清单 | natnew |
| 主链接 | <https://github.com/google-research/rlds> |
| 代码/仓库 | <https://github.com/google-research/rlds> |

## 核心原理

Standardized format and tooling for logged trajectories used across robot-learning datasets.

该条目在 Physical AI 清单中的角色是 **dataset**，分组 **Datasets**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/google-research/rlds> |
| 代码/仓库 | <https://github.com/google-research/rlds> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |
| 数据模态 | **格式层不限定模态**：episode/step 结构可承载图像、本体状态、动作、语言等任意观测字段，具体模态由装入的数据集决定（据官方简介，以官方文档 / 数据卡为准） |
| 重定向就绪度 | **不适用（格式层）**：RLDS 是 episode 存储格式与工具链规范本身，重定向就绪度取决于装入其中的具体数据集，不由格式决定（据清单与官方简介判断，以官方文档 / 数据卡为准） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 机制与架构图

```mermaid
flowchart LR
    A["多模态原始观测: 图像 / 本体状态 / 动作 / 语言"] --> B["RLDS 格式层 (Episode / Step 结构与工具链)"]
    B --> C["跨本体机器人学习数据集存储与读取 (如 OXE 等)"]
    C --> D["模仿学习 (IL) 与 VLA 训练消费"]
    B --> E["模态与重定向就绪度取决于装入其中的具体数据集"]
```

## 源码运行时序图

依据 `google-research/rlds` `README.md` 与 `rlds/transformations/`（如 `dataset_truncate.py`），展示把 TFDS 回合数据集转为标准化 RL 步/回合变换管道的数据流。

```mermaid
sequenceDiagram
  autonumber
  participant Env as "EnvLogger / RLDS Creator / TFDS"
  participant DS as "rl_ds (tf.data.Dataset Episode 表)"
  participant Trans as "rlds.transformations (batched/truncate)"
  participant Train as "Offline RL / IL 训练读取"
  Env->>DS: 按 observation / action / reward / is_first / is_last 存储回合
  Train->>Trans: 注册滑动窗口、截断或步长重组变换
  Trans->>DS: 在图模式下惰性变换 step 嵌套数据集
  DS-->>Train: 输出对齐批次张量供模仿学习或离线 RL 消费
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

- [机器人策略学习流程](../methods/robot-policy-learning.md)：了解任务、训练信号与策略评估。
- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：了解采集、同步与数据质量检查。

## 参考来源

- [`sources/repos/pai_awesome_dataset_093_rlds.md`](../../sources/repos/pai_awesome_dataset_093_rlds.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/google-research/rlds>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/google-research/rlds)

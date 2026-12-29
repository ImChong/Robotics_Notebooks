---
type: entity
project_id: open-agentic-robotics
project: https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics
tags: [dataset, agentic, robotics, data, tool-use]
status: complete
updated: 2026-12-29
summary: "OAR v0.1 将14个机器人智能体来源的128719条记录整理为带来源、实际上下文、动作反馈、资格和校验信息的 JSONL 与 TAR 配对。"
original:
  - ../../sources/datasets/open-agentic-robotics.md
sources:
  - ../../sources/datasets/open-agentic-robotics.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/robot-policy-learning.md
  - ./paper-pear-robot-use-rl.md
  - ./paper-guava-harness.md
  - ./robocurve.md
  - ../../roadmap/depth-embodied-data.md
---

# Open Agentic Robotics（OAR）：统一机器人 Agent 执行记录数据集

## 一句话定义

以原来源为分区，统一语言模型 Agent 的实际观测、工具调用、执行结果、可审计上下文和许可信息，供执行分析及训练数据治理；不等同于纯粹真机示教。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| OAR | Open Agentic Robotics | 本数据集合 |
| JSONL | JSON Lines | 每行一个记录 |
| TAR | Tape Archive | 未压缩媒体归档 |
| SHA | Secure Hash Algorithm | 资源内容完整性校验 |
| VLM | Vision-Language Model | 实际观察及调用的模型 |

## 为什么重要

机器人 Agent 数据包含任务决策、感知、失败、反馈及重新规划，具有比机器人关节轨迹更丰富的上下文，但混淆哪些数据是 actor 看到、哪些是事后证据会引入训练泄漏。

## 核心原理

- OAR v0.1 根和逐来源 manifest 固定记录、来源版本、许可、媒体大小及 SHA。每个同号 episode JSONL.gz + media TAR 构成自包含配对；目录中 catalog 是轻量检索索引，不是完整轨迹。
- 记录内 task、environment、actors、interface、trajectory、result、rights、annotations、tags、extras；t_ms/capture_t_ms 相对来源时间，不可无依据跨源同步。
- 训练须根据 context 和 prefix 边界判断真实输入；恢复文本、工具解析结果与原始响应不重复计作训练 target，验证器、未来反馈和额外相机不得默认输入。
- 训练资格显式 false、EFE 缺来源资格、EP-100 缺明确资格均由默认 reader 过滤；include_ineligible 仅用于明确评估和审计。原始 JSONL 绕过保护。

## 流程总览

```mermaid
flowchart LR
  S["14 个原始来源"] --> P["来源版本与权利清单"]
  P --> E["JSONL 记录 + 同号媒体 TAR"]
  E --> V["offset、length、SHA 校验"]
  E --> H["实际上下文边界和资格检查"]
  V --> D["可追溯观测"]
  H --> T["训练切片或独立评测"]
  D --> T
```

## 数据规模与质量

| 条目 | 数量 / 条件 |
|---|---|
| 记录 | 128,719；部分为前缀、session、仿真及真实混合 |
| 分区 | 14 来源，365 对配对 |
| 媒体 | 约817.01 GB；episode文件约12.71 GB，共829.72 GB |
| PEAR LIBERO | 76,081；52,516成功，17,454失败，6,111未知/中断 |
| PEAR real | 双臂YAM 148（53成功/95失败），避免混入对应 held-out |
| Robocurve | 8,300真机，包括59前缀 |
| Guava | 2,268精选仿真轨迹，714分支，不能估计原策略成功率 |
| 重定向就绪度 | 未评估，跨来源接口、轨迹前缀、坐标/单位与目标本体不同，须独立校验与映射后才可训练或执行 |
| 坐标约定审计 | 2,374 episode、45,232调用标记事先约定不可核实；EP-100另有episode级标注 |

清单哈希14/14与根索引一致；各源统计求和一致，不等于亲自逐条审计全量数据。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant E as toolkit example
  participant R as reader.iter_episodes
  participant G as episode shard
  participant T as reader.read_asset
  participant M as matching TAR
  E->>R: shard path and include_ineligible
  R->>G: gzip JSONL read
  R-->>E: eligible episodes
  E->>E: locate first tool call and image
  E->>T: episode path and asset block
  T->>M: validate pair name, seek offset, read length
  T->>T: verify SHA256
  T-->>E: image bytes or error
```

固定 revision 标准库 Python 3.11+ reader：`iter_episodes` 供资格过滤，`read_bundle_member` 从有界 ZIP slice 读独立证据成员。无需解析或执行历史工具程序。CPU 合成测试的6项对资格、完整性与配对边界验证均通过；未下载真实媒体。

## 工程实践

- 用来源及 episode family 对数据分组，先排除基准泄漏，再根据实际上下文和执行记录生成监督切片。
- 原始历史动作只作数据，绝不直接运行其中代码；坐标约定无法核实的记录不宜直接作为运控真值。
- 固定版本和逐源许可并保存 hash；部分源作者授权再分发不代表任意训练或商业利用都授权。

## 局限与风险

数据不是统一硬件/采集协议，不可直接比较混合记录的原始成功率。未完整下载或运行每个任务。MITNC-1.0 非标准 MIT 许可，有特定主体排除条款，原始第三方许可和数据使用约束分别核对。

## 关联页面

- [数据管线](../methods/robot-learning-data-pipelines.md)
- [机器人策略学习](../methods/robot-policy-learning.md)：区分实际执行动作、事后标注和 agent 意图监督。
- [PEAR](paper-pear-robot-use-rl.md)
- [Guava Harness](paper-guava-harness.md)
- [Robocurve](robocurve.md)
- [具身数据路线](../../roadmap/depth-embodied-data.md)

## 参考来源

- [OAR 固定数据集与原始格式归档](../../sources/datasets/open-agentic-robotics.md)

## 推荐继续阅读

- [固定格式说明](https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/blob/6ed7c5b198bdeb80675769c07e3eb1940cef473d/FORMAT.md)

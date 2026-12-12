---
type: entity
tags: [paper, repo, tooling, dataset, annotation, lerobot]
status: complete
updated: 2026-12-12
project_id: facet
arxiv: "2612.08839"
project: https://sage-physicalai.github.io/FACET-HOMEPAGE/
code: https://github.com/Sage-PhysicalAI/FACET
repository_owner: Sage-PhysicalAI
summary: "在不改写原始 LeRobot v3 记录的前提下输出筛选决定与对齐的多模态标签。"
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/vla.md
original: ../../sources/papers/facet-arxiv-2612-08839v1.md
sources:
  - ../../sources/papers/facet-arxiv-2612-08839v1.md
---

# FACET: An Efficient Toolkit for Robotics Dataset Filtering and Multimodal Annotation（机器人数据筛选与多模态标注）

## 一句话定义

FACET 把训练数据准备拆成独立的筛选（DFP）和标注（DAP），两条管线共享原记录索引，但无需依赖彼此的结果。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| DFP | Data Filter Pipeline | 输出保留/排除决定及帧段 |
| DAP | Data Annotation Pipeline | 生成对齐索引的附加监督 |

## 为什么重要

过滤阈值或标注模型改变时，可以重算对应结果，不必重建视频、状态和动作文件。几何标签可作训练辅助，但不是策略动作的真值。

## 核心原理

DFP 提供 10 种检查，包括运动突变、状态动作错位和重复轨迹；DAP 提供 10 类产品，包括深度、法线、光流、分割、表征和相机位姿。标注产品数不等于执行节点数，一个标定节点能同时写相机位姿与末端轨迹。

```mermaid
flowchart LR
  A["只读：LeRobot v3 视频及 Parquet"] --> B["DFP：规则检查"] --> D["帧段和保留决定"]
  A --> C["DAP：各节点推理"] --> E["按 episode、camera、frame 对齐的标注"]
  D --> F["逻辑训练视图"]
  E --> F
```

## 工程实践

[公开标注](https://huggingface.co/datasets/InternRobotics/FACET)覆盖 ABC-130K、AgiBotWorld、RoboTwin、ABC-Sim 的一部分，按数据卡分项合计约 1,086 h，仅为附加标签。按源版本和原索引连接；不同来源在同一视频文件中的首帧偏移规则不同，尤其不能把 ABC-130K 过滤前的源时间戳直接套到标注视频。


- **许可证：** 公开标签卡标注 Apache-2.0 并需申请文件访问；原记录与模型权重遵循各自条款。
- **重定向就绪度：** 标注不是可直接训练控制器的完整轨迹，也没有把不同本体重定向到统一动作空间。

## 源码运行时序图

[固定源码的 DFP/dfp/cli.py](https://github.com/Sage-PhysicalAI/FACET/blob/73b63632d0576987294b3b2109d01b0e3b2ce5b0/DFP/dfp/cli.py) 中，`run` 将配置和目标传给 `run_shard`；多分片另有 `aggregate` 子命令。此图只追踪已核实的 DFP CLI 边界，不将 DAP 的独立环境调度画成 DFP 的子调用。

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as DFP CLI
    participant F as load_run_config
    participant P as run_shard
    U->>C: run，配置与 output 或 work
    C->>F: 读取 YAML 和 CLI overrides
    F-->>C: 已校验的运行配置
    C->>P: 传入配置、分片与输出位置
    P-->>C: 返回写入的目录
    C-->>U: 输出 run complete 和目录
```

## 局限与风险

6,400 条 ABC-130K 轨迹测得 16.8× 是 DFP 并行执行耗时的比较，不包括准备、排队和上传。RoboTwin 探索性策略结果为单种子；深度等辅助目标在该设置有改善，不说明任意辅助标注会提升真机表现。标注文件与原数据、第三方模型分别受各自条款约束。

## 关联页面

- [机器人学习数据流水线](../methods/robot-learning-data-pipelines.md)
- [视觉-语言-动作模型](../methods/vla.md)

## 参考来源

- [一手资料核对](../../sources/papers/facet-arxiv-2612-08839v1.md)

## 推荐继续阅读

- [机器人学习数据流水线](../methods/robot-learning-data-pipelines.md)
- [视觉-语言-动作模型](../methods/vla.md)

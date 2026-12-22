---
type: entity
project_id: zdtaichu-5-1-rua-rl
project: https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL
dataset: https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-RL
repository_owner: TaichuAI
tags: [dataset, robot-use-agent, reinforcement-learning, simulation, manipulation]
status: complete
updated: 2026-12-22
original:
  - ../../sources/datasets/zdtaichu-5-1-rua-rl.md
sources:
  - ../../sources/datasets/zdtaichu-5-1-rua-rl.md
related:
  - ./zdtaichu-5-1-4b.md
  - ./dataset-zdtaichu-5-1-rua-sft.md
  - ../methods/reinforcement-learning.md
  - ../methods/robot-learning-data-pipelines.md
summary: "11,891 个 LIBERO 和 RoboTwin 在线 RL 环境起点，Parquet 保存任务/场景/seed 与初始请求，实际动作、奖励由仿真 rollout 产生，不是离线 RL 轨迹库。"
---

# ZDTaichu5.1-RUA-RL：在线机器人强化学习起点清单 | Online RUA Rollout Start Manifests

## 一句话定义

发布的 RL 数据是**可重置任务的起点**，不是动作轨迹；训练时必须启动相应仿真器，让机器人智能体从这些起点交互，得到在线奖励。

## 英文缩写速查

- RL：Reinforcement Learning，强化学习。
- RUA：Robot-Use Agent。
- PPO：Proximal Policy Optimization，近端策略优化。

## 为什么重要

可区分后训练的数据配方与模型自己执行生成的经验。固定起点使训练/验证场景的分离与失败归因更清晰，但没有仿真资源、奖励和执行器时只有一份任务表。

## 核心原理

| 环境 | train 起点 | validation 起点 | 任务量 |
|---|---:|---:|---:|
| LIBERO | 6,711 | 80 | 40 |
| RoboTwin | 5,000 | 100 | 50 |
| 合计 | 11,711 | 180 | — |

训练 seed 为 LIBERO 1000–1183、RoboTwin 201100–201199。验证分别使用 LIBERO swap suites 的 0–4 和 RoboTwin 的 100000–100115；发布方称训练起点与评测/测试种子分离。11,891 不是机器人完成的任务次数。

```mermaid
flowchart LR
  M["Parquet 起点"] --> R["仿真 reset: suite/task/seed"]
  R --> A["RUA 生成请求和代码"]
  A --> E["环境执行及观测"]
  E --> A
  E --> O["终局和请求级证据"]
  O --> P["在线 rollout 后做 PPO 更新"]
```

## 工程实践

每行包含 `data_source`、`agent_name`、初始 `prompt`、规则式 reward 配置及 `extra_info.robot_episode.cell` 的 suite/task/seed。清单通过 `DATA_ROOT` 或分别传入 `TRAIN_FILE`、`VAL_FILE` 交给官方 RL launcher，它不在启动时重写原始数据。公开训练快照按环境分别提交 Ray job，需自行准备仿真和模型服务；作者文档的当前策略用宿主确认结果与请求错误、请求级 GAE、成功 replay 和 PPO，不能仅靠数据文件复现全部奖励与原始成绩。

## 局限

只有任务起点和配置字段，没有 RGB/动作/奖励的离线完整序列，不能直接做离线动作 BC 或跨机器人轨迹重定向。许可证 CC BY-NC 4.0 及上游基准条件。训练/验证 seed 分离声明不等于独立实机泛化证明。

## 关联页面

- [ZDTaichu5.1-4B](./zdtaichu-5-1-4b.md)
- [RUA-SFT 轨迹](./dataset-zdtaichu-5-1-rua-sft.md)
- [强化学习](../methods/reinforcement-learning.md)
- [机器人学习数据流水线](../methods/robot-learning-data-pipelines.md)

## 参考来源

- [RL 数据卡、统计和文件清单](../../sources/datasets/zdtaichu-5-1-rua-rl.md)
- [ModelScope 数据镜像](https://modelscope.cn/datasets/TaichuAI/ZDTaichu5.1-RUA-RL)

## 推荐继续阅读

从一行起点识别所属仿真任务、seed 和 prompt，再追踪执行结果如何进入 rollout 和策略更新。

---
type: entity
project_id: lend-me-your-hands
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-12
arxiv: "2612.15069"
project: https://kevin2000a.github.io/lend_me_your_hands/
code: https://github.com/kevin2000A/LendMeYourHands
original:
  - ../../sources/papers/lend-me-your-hands.md
sources:
  - ../../sources/papers/lend-me-your-hands.md
  - ../../sources/repos/lend-me-your-hands.md
  - ../../sources/sites/lend-me-your-hands.md
related:
  - ../methods/generative-world-models.md
  - ../methods/behavior-cloning.md
summary: "用受控对照衡量第一视角人类数据能替代多少机器人预训练收益。"
---

# 仅用第一视角人类数据预训练 WAM / Lend Me Your Hands: Exploring Egocentric-Only Pretraining of World Action Models

## 一句话定义

用受控对照衡量第一视角人类数据能替代多少机器人预训练收益。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| WAM | World Action Model | 联合学习视频和机器人动作的模型 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 上海人工智能实验室、中国科学技术大学、上海交通大学、浙江大学等 |
| 作者或维护者 | Kaiwen Song、Tenghui Wang、Kerui Ren、Yuping He 等 |

用受控对照衡量第一视角人类数据能替代多少机器人预训练收益。

## 核心原理

将人手和机器人的动作映射到统一 80 维布局；空输入槽补零，空输出槽不计入损失。在保持后训练流程固定时逐项改变动作参考系、关节监督和视频输入。人类数据只用于预训练，策略仍用机器人示范适配。

```mermaid
flowchart LR
  S0["将公开注释与上游媒体对齐"] --> S1
  S1["生成训练混合清单"] --> S2
  S2["Accelerate 启动配置化训练"] --> S3
  S3["按间隔写权重和训练状态"]
```

## 源码运行时序图

固定提交 [`50d32a82f`](https://github.com/kevin2000A/LendMeYourHands/tree/50d32a82f4383ba077eeb6bdff31a84ffd605480)，依据[源码入口](https://github.com/kevin2000A/LendMeYourHands/blob/50d32a82f4383ba077eeb6bdff31a84ffd605480/)静态追踪，未运行完整训练或评测。

```mermaid
sequenceDiagram
  participant U as 入口
  participant P as 任务管线
  participant E as 执行模块
  participant O as 产物
  U->>P: s
  P->>E: c
  E->>E: r
  E-->>O: i
```

## 评测与证据

MIT 训练代码和预训练/下游权重公开；数据仓只公开 OpenAoE 与 Gen-HumanEgo 两源的处理后注释，不打包原始视频。其余来源的处理后注释不可假定已发布。

## 与其他工作的对比

- **对比纯机器人数据预训练**：以受控对照方式量化第一视角人类视频在统一 80 维动作布局下可替代多少机器人预训练收益，而非假设纯人类视频可直接替代机器人示教。
- **对比直接拼接异构数据**：在保持后训练流程固定的前提下，逐项消融动作参考系、关节监督与视频输入对迁移收益的贡献。

## 结论

第一视角人类数据在统一动作布局下可为世界动作模型提供可量化的预训练增益，但下游策略适配仍须依赖机器人示范数据。

- 复现或迁移该预训练范式时，须严格锁定数据时间窗、80 维动作掩码（空输出槽不计损失）、相机视角与关节表示。
- 不可将仿真环境中的预训练替代比例直接外推为真机数据成本节省，也不能省略机器人后训练。
- 使用公开数据仓时注意仅 OpenAoE 与 Gen-HumanEgo 提供了处理后注释，原始视频需另行核对获取。

## 工程实践

复现要锁定数据窗口、动作掩码、相机与关节表示。论文表示将发布代码、标注和权重；所查项目页的 Code/Data/Checkpoints 入口未指向独立下载地址，不能写作已验证可下载。

## 局限与风险

结论不是按小时成本等价，更不说明纯人类视频足以直接控制机器人；两个仿真评测的结果不代表真机通用性。

## 关联页面

- [方法入口：generative-world-models](../methods/generative-world-models.md)
- [交叉阅读：behavior-cloning](../methods/behavior-cloning.md)

## 参考来源

- [论文原文归档](../../sources/papers/lend-me-your-hands.md)
- [官方发布材料](../../sources/repos/lend-me-your-hands.md)
- [官方项目入口](../../sources/sites/lend-me-your-hands.md)

## 推荐继续阅读

- [Lend Me Your Hands: Exploring Egocentric-Only Pretraining of World Action Models（arXiv HTML）](https://arxiv.org/html/2612.15069v1)
- [权重集合](https://huggingface.co/collections/kevin0002/lend-me-your-hands) · [公开注释](https://huggingface.co/datasets/kevin0002/LendMeYourHands-data)

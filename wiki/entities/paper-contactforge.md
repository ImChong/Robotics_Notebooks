---
type: entity
project_id: contactforge
arxiv: "2612.11705"
project: https://contactforge.github.io/
code: https://github.com/contactforge/ContactForge
status: complete
updated: 2026-12-09
tags: [paper, dexterous-manipulation, world-model, contact]
summary: "用连续手物距离场训练共享可微世界模型，再为每条示范分别优化策略，降低联合和增量学习成本。"
original:
  - ../../sources/papers/contactforge_arxiv_2612_11705.md
sources:
  - ../../sources/papers/contactforge_arxiv_2612_11705.md
related:
  - ../methods/model-based-rl.md
  - ../concepts/contact-rich-manipulation.md
---

# ContactForge：共享接触世界模型摊薄灵巧技能学习成本 | ContactForge: Amortizing Dexterous Skill Learning via a Shared Contact-Centric World Model

## 一句话定义

ContactForge 不让多条示范共用同一控制策略，而是让各自独立的策略和价值网络共享一个显式预测手物接触的可微世界模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HOI | Human–Object Interaction | 示范中人与物体的交互 |
| IK | Inverse Kinematics | 离线求解机器人手参考轨迹 |
| SR | Success Rate | 达到对象轨迹误差判据的示范比例 |
| TTT | Time to Termination | 每条轨迹分摊的训练 GPU 时间 |
| WM | World Model | 学习接触与对象状态转移的世界模型 |

## 为什么重要

接触频繁建立与解除时，策略要学的不只是关节参考，还包括同一动作如何改变手物相对几何和物体运动。把这些动力学放到共享模型，而不是重复塞进每个策略，有利于复用[接触丰富操作](../concepts/contact-rich-manipulation.md)的经验。

## 核心原理

重定向后每条示范提供手构型与物体位姿参考。世界模型用固定手表面点到物体表面的最近距离表示接触状态；它不是二值接触标签，也不是力传感器读数。接触演化与以接触为条件的物体演化分开预测。各策略的模拟器转移汇入共享回放，策略则从自己的状态出发做想象 rollout，经可微模型反传并用 critic 估计回报；这是[基于模型强化学习](../methods/model-based-rl.md)的知识共享方式，不是部署时做实时优化。

## 流程总览

```mermaid
flowchart LR
    A["DexHOI 示范重定向"] --> B["每条轨迹的策略与 critic"]
    B --> C["仿真执行并收集状态、动作和距离场"]
    C --> D["共享回放"]
    D --> E["学习接触与接触条件下的物体演化"]
    E --> F["按示范想象 rollout 并反传"]
    F --> B
    E --> G["初始化未见示范的世界模型"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as training/train.py
    participant C as experiment_config
    participant J as sequence_jobs
    participant W as SharedWMRunner
    participant S as 仿真采样与回放
    participant P as 策略与 critic 更新
    CLI->>C: load、validate 清单及参考轨迹
    alt 增量 per_sequence
        CLI->>J: 按序列生成独立子运行
        J->>W: 各自从同一世界模型检查点初始化
        W->>P: 冻结世界模型，以参考状态启动想象预热
    else 联合 shared
        CLI->>W: 从解析后的计划构建共享 runner
    end
    loop 迭代更新
        W->>S: collect_steps 并汇入回放
        S-->>W: 转移和接触监督
        W->>W: wm_update
        W->>P: 各策略分别做想象更新
    end
    W-->>CLI: 保存检查点与训练结果
```

入口为 `training/run.sh` 和 `training/train.py`；增量序列之间不传递训练后的模型。IK 在预处理离线执行，不在训练循环重跑。

## 工程实践

- 公开配置以 SHARPA 抓放为主。先按 README 准备数据与每序列仿真文件，再分别使用 `training/run.sh pick_and_place` 与 `training/run.sh pick_and_place_test --wm-checkpoint checkpoints/sharpa_pick_and_place_wm.pt`。前者共享模型，后者按序列从相同模型启动。
- 预处理把 400 Hz 原始片段重采样为 60 Hz，并生成 2,377 点的接触标签；替换手型时要重新准备几何与点映射。论文分割：联合 80 条抓放和 52 条旋转，增量留出 20 条和 8 条。
- 代码固定于 [cbb8a7a](https://github.com/contactforge/ContactForge/tree/cbb8a7a8920549d9f8eb81d64aa2a0698e521cfd)。DexHOI 需申请访问；发现抓放 WM 权重，未在公开入口核实旋转配置与对应权重。

## 评测与结果

| 设定 | ContactForge 抓放 SR / TTT | ContactForge 手内旋转 SR / TTT | 同设定无显式接触的旋转 SR / TTT |
|---|---:|---:|---:|
| 联合（表 I） | 100% / 0.06 GPU-h | 88.5% / 0.10 GPU-h | 80.8% / 0.12 GPU-h |
| 增量（表 II） | 100% / 0.033 GPU-h | 100% / 0.034 GPU-h | 87.5% / 0.064 GPU-h |

成功判据为物体轨迹误差低于 20 mm、30°。论文的联合总 GPU 时间除以轨迹数；不是部署推理延迟。增量旋转仅 8 条，结果不等于跨手型泛化或真机成功。

## 对比与选型

与不显式预测接触的同设定版本相比，显式接触的收益在手内旋转上更明显。评估新任务时应分别记录是否达标与达标所需算力，不能用抓放的满分替代接触密集任务的比较。

## 结论

共享接触物理而不共享控制参数，最值得用于需要反复获取相近接触技能的训练流程。

- 以轨迹跟踪阈值对齐各对照，不把 SR 写成开放世界任务完成率。
- 抓放更直接体现成本收益；较复杂旋转同时体现成功率与成本差异。
- 增量评估应保持示范留出，且不要让各个新策略串用已更新的世界模型。
- 用发布的抓放配置做复现起点，不用旋转表格替代未公开的配置。

## 局限与风险

论文实验在仿真完成，没有报告真机闭环复现；距离场没有直接测量接触力。收益依赖示范重定向、模型质量及共享的接触分布。

## 关联页面

- [基于模型强化学习](../methods/model-based-rl.md)
- [接触丰富操作](../concepts/contact-rich-manipulation.md)

## 推荐继续阅读

- [DexHOI 数据论文](https://arxiv.org/abs/2611.39826)

## 参考来源

- [ContactForge 原文、官方仓库与核查记录](../../sources/papers/contactforge_arxiv_2612_11705.md)

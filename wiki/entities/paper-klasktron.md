---
type: entity
project_id: klasktron
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2027-01-02
arxiv: "2611.03138"
project: https://idscethzurich.github.io/klask_hardware/
code: https://github.com/IDSCETHZurich/klask_hardware
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../overview/hub-embodied-eval-benchmark.md
sources:
  - ../../sources/papers/klasktron_arxiv_2611_03138.md
  - ../../sources/repos/klasktron.md
  - ../../sources/sites/klasktron.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
summary: "KlaskTron（arXiv:2611.03138）：用双CoreXY驱动的桌面对抗平台连接硬件、数字孪生与强化学习；通过学习执行器模型支持仿真策略转移，适合研究高速接触和多智能体竞争。"
original:
  - ../../sources/papers/klasktron_arxiv_2611_03138.md
  - ../../sources/repos/klasktron.md
authors:
  - "Aswin Ramachandran"
  - "Jona Schulz"
  - "Maurus Derungs"
  - "Carlo Angelini"
  - "Tobias Meier"
  - "Raffaello D'Andrea"
---

# KlaskTron（arXiv:2611.03138）

**KlaskTron**（*KlaskTron: An Open-Source Platform for Physical Adversarial Multi-Agent RL*，[arXiv:2611.03138](https://arxiv.org/abs/2611.03138)，[项目页](https://idscethzurich.github.io/klask_hardware/)，[代码](https://github.com/IDSCETHZurich/klask_hardware)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「评测、数据与基准」组。

> 署名核对（2027-01-02）：[arXiv:2611.03138v1 作者元数据](https://arxiv.org/abs/2611.03138v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**用双CoreXY驱动的桌面对抗平台连接硬件、数字孪生与强化学习；通过学习执行器模型支持仿真策略转移，适合研究高速接触和多智能体竞争。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| KlaskTron | KlaskTron: An Open-Source Platform for Physical Adversarial Multi-Agent RL | 本文方法 / 基准的简称 |

## 为什么重要

- 在桌面对抗中研究真机多智能体学习。
- 公开机械图档、ROS 2 硬件接口与策略部署栈。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.03138](https://arxiv.org/abs/2611.03138) |
| **开源** | 公开硬件与 ROS 2 仓库 |
| **要点** | 用双CoreXY驱动的桌面对抗平台连接硬件、数字孪生与强化学习；通过学习执行器模型支持仿真策略转移，适合研究高速接触和多智能体竞争。 |
| **文内指标** | 见下文的原文评测。 |

### 方法流程图

```mermaid
flowchart TD
  HW["双 CoreXY 驱动桌面对抗硬件平台"] <-->|"物理状态与数据采集"| ACT["学习执行器模型"]
  ACT --> TWIN["数字孪生仿真环境"]
  TWIN --> MARL["多智能体强化学习 (高速接触与竞争策略)"]
  MARL -->|"仿真策略转移"| HW
```

## 源码运行时序图

定位依据为硬件仓的 ROS 2 启动文件与 klask_software 的部署说明。

```mermaid
sequenceDiagram
    participant I as klask_imaging_pkg
    participant S as state_estimator_node
    participant P as klask_player_pkg
    participant D as klask_motor_commander / Player
    I->>S: 校正后的台面图像
    S->>S: 估计球与击杆的位置和速度
    S-->>P: State 消息
    P->>D: 速度参考
    D->>D: CoreXY 换算及边界检查
    D-->>I: 台面运动进入后续相机观测
```

策略节点在 [klask_software](https://github.com/IDSCETHZurich/klask_software)。感知、低层控制与机械资料在 [klask_hardware](https://github.com/IDSCETHZurich/klask_hardware)。

## 实验与评测

- 上机超过 30 局未观察到论文所定义的硬件故障。与休闲玩家的 10 局对照中，策略胜率为 10%。
- 理想 PD 加域随机化的方案迁移失败。采用辨识执行器模型后，作者在关闭域随机化的设置中观察到零样本迁移。

## 工程实践

分开检查相机图像率、估计器发布率与电机速度跟踪。台架报告速度跟踪 RMSE 0.013 m/s；评测还需记录击球接触频率、回合长度和得分。附录 C 的辨识数据口径与 [模仿学习基准](./paper-klasktron-il-adversarial-benchmark.md) 所用部署版本的 ±0.2 m/s 限幅不同。

## 局限与风险

仿真基线省去原版磁性障碍物。真机人机胜率取自一组对局；磁耦合滑移、制动距离和状态估计误差继续影响进攻表现。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**在桌面对抗中研究真机多智能体学习：用双CoreXY驱动的桌面对抗平台连接硬件、数字孪生与强化学习；通过学习执行器模型支持仿真策略转移，适合研究高速接触和多智能体竞争。**

1. 公开机械图档、ROS 2 硬件接口与策略部署栈。
2. 核心机制：用双CoreXY驱动的桌面对抗平台连接硬件、数字孪生与强化学习；通过学习执行器模型支持仿真策略转移，适合研究高速接触和多智能体竞争。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)
- [具身评测基准选型闭环（知识链）](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [KlaskTron 官方仓库](../../sources/repos/klasktron.md)

- [klasktron_arxiv_2611_03138.md](../../sources/papers/klasktron_arxiv_2611_03138.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.03138](https://arxiv.org/abs/2611.03138)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.03138)
- [项目页](https://idscethzurich.github.io/klask_hardware/)
- [https://github.com/IDSCETHZurich/klask_hardware](https://github.com/IDSCETHZurich/klask_hardware)

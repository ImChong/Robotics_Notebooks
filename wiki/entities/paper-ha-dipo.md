---
type: entity
project_id: ha-dipo
tags:
  - paper
  - control
  - planning
status: complete
updated: 2026-10-28
arxiv: "2610.33584"
project: https://ha-dipo.github.io/
code: https://github.com/ha-dipo/ha-dipo-sim2sim
related:
  - ../tasks/manipulation.md
  - ../concepts/impedance-control.md
  - ../concepts/llm-robotics-control-interfaces.md
  - ../methods/diffusion-policy.md
  - ../overview/embodied-station-2026-10-28-59-papers-technology-map.md
sources:
  - ../../sources/papers/ha_dipo_arxiv_2610_33584.md
  - ../../sources/repos/ha_dipo.md
  - ../../sources/sites/ha-dipo.md
  - ../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md
summary: "HA-DiPO（arXiv:2610.33584）：将团队协调与各身体的运动控制分层，以扩散策略表达协同动作分布。"
original:
  - ../../sources/papers/last500-20261212-rank-330.md
---

# HA-DiPO（arXiv:2610.33584）

**HA-DiPO**（*HA-DiPO: Diffusion Policy Optimization for Heterogeneous Cooperative Transport*，[arXiv:2610.33584](https://arxiv.org/abs/2610.33584)，[项目页](https://ha-dipo.github.io/)，[代码](https://github.com/ha-dipo/ha-dipo-sim2sim)）来自 [具身智能小站 2026-10-28 盘点](../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)，属「控制、规划与系统」组。

## 一句话定义

**将团队协调与各身体的运动控制分层，以扩散策略表达协同动作分布。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HA-DiPO | HA-DiPO: Diffusion Policy Optimization for Heterogeneous Cooperative Transport | 本文方法 / 基准的简称 |

## 工程实践

一对本体的配合不证明任意力限、形态或负载下的安全；执行时需分别记录各机器人的参与和失败。

## 局限与风险

一对本体的配合不证明任意力限、形态或负载下的安全；执行时需分别记录各机器人的参与和失败。

## 为什么重要

- 异构机器人各自控制，共同搬运。执行依赖本地机器人和载荷观测，无需伙伴状态或通信；通过仿真、异构真机和人机搬运展示。
- 开源结论：**已开源**（步骤 2.5，2026-10-28）。仓库可达（git ls-remote）。项目页 HTTP 200。
- 同期同组工作见 [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.33584](https://arxiv.org/abs/2610.33584) |
| **开源** | **已开源** |
| **要点** | 将团队协调与各身体的运动控制分层，以扩散策略表达协同动作分布。 |
| **文内指标** | 公众号转述：执行依赖本地机器人和载荷观测，无需伙伴状态或通信；通过仿真、异构真机和人机搬运展示。 |

## 源码运行时序图

以下为按仓库入口（`ha-dipo/ha-dipo-sim2sim`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as ha-dipo/ha-dipo-sim2sim
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 HA-DiPO 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

- 公众号转述：执行依赖本地机器人和载荷观测，无需伙伴状态或通信；通过仿真、异构真机和人机搬运展示。
- **读法：** 本页为索引级摘要，依据公众号转述的官方摘要与仓库信息整理；逐项数字与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [潜在动作、免渲染事件仿真与机器人评测：具身智能小站 10-28 期 59 篇阅读坐标](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**异构机器人各自控制，共同搬运：执行依赖本地机器人和载荷观测，无需伙伴状态或通信；通过仿真、异构真机和人机搬运展示。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。项目页 HTTP 200。
2. 核心机制：将团队协调与各身体的运动控制分层，以扩散策略表达协同动作分布。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 关联页面

- [manipulation](../tasks/manipulation.md)
- [impedance-control](../concepts/impedance-control.md)
- [llm-robotics-control-interfaces](../concepts/llm-robotics-control-interfaces.md)
- [diffusion-policy](../methods/diffusion-policy.md)
- [embodied-station-2026-10-28-59-papers-technology-map](../overview/embodied-station-2026-10-28-59-papers-technology-map.md)

## 参考来源

- [ha_dipo_arxiv_2610_33584.md](../../sources/papers/ha_dipo_arxiv_2610_33584.md)
- [wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md](../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md)
- [arXiv:2610.33584](https://arxiv.org/abs/2610.33584)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.33584)
- [项目页](https://ha-dipo.github.io/)
- [https://github.com/ha-dipo/ha-dipo-sim2sim](https://github.com/ha-dipo/ha-dipo-sim2sim)


## 一手证据核对：异构协作搬运、实验对照与限制

论文以扩散策略支持不同本体在搬运时协作，并在共享任务条件比较与简单控制策略的差别。

一对本体的配合不证明任意力限、形态或负载下的安全；执行时需分别记录各机器人的参与和失败。

- [原文核对归档](../../sources/papers/last500-20261212-rank-330.md)。

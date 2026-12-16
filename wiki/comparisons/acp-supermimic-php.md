---
type: comparison
tags: [humanoid, locomotion, reinforcement-learning, world-model, contact, comparison]
status: complete
updated: 2026-12-15
summary: "比较 ACP 的接触规划、SuperMimic 的世界模型训练、PHP 的感知跑酷及社区版 SuperMimic Parkour 的关联与边界。"
related:
  - ../entities/paper-acp-humanoid-mobility.md
  - ../entities/paper-supermimic.md
  - ../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md
  - ../entities/supermimic-parkour.md
sources:
  - ../../sources/papers/acp_arxiv_2610_31608.md
  - ../../sources/papers/supermimic_arxiv_2610_28480.md
  - ../../sources/papers/php_parkour_arxiv_2602_15827.md
  - ../../sources/repos/php_parkour.md
  - ../../sources/repos/supermimic-parkour.md
original:
  - ../../sources/papers/acp_arxiv_2610_31608.md
  - ../../sources/papers/supermimic_arxiv_2610_28480.md
  - ../../sources/papers/php_parkour_arxiv_2602_15827.md
  - ../../sources/repos/php_parkour.md
  - ../../sources/repos/supermimic-parkour.md
---

# ACP、SuperMimic 与 PHP：接触规划、训练方法和跑酷数据

## 一句话定义

这张对照表用三篇论文及公开仓库区分在线接触规划、可微世界模型训练和跑酷动作数据，给出各自输入、输出与评测边界。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ACP | Attention-based Contact Planner | 根据地形与目标预测身体接触的规划器 |
| PHP | Perceptive Humanoid Parkour | 利用感知与动作匹配进行人形跑酷的项目 |
| BPTT | Backpropagation Through Time | 沿世界模型预测轨迹反传梯度的方法 |

## 为什么重要

训练时的世界模型、部署时的接触规划，以及离线动作匹配都可能改变跑酷效果。对比时需先对齐训练和部署阶段，并明确哪些模块进入在线控制环。

## 核心机制与关系

| 项目 | 重点 | 推理或训练中使用的关键机制 | 实验范围 |
|---|---|---|---|
| [ACP](../entities/paper-acp-humanoid-mobility.md) | 接触引导的人形移动 | 接触规划器和全身控制器使用地形、本体感知与目标；部署不输入参考动作 | 论文与项目页展示复杂地形移动 |
| [SuperMimic](../entities/paper-supermimic.md) | 高效训练通用动作跟踪器 | 用仿真转移拟合可微世界模型，通过想象轨迹优化策略 | 项目页展示仿真与 G1 实机动作跟踪 |
| [PHP](../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md) | 深度感知和跑酷技能链 | 离线动作匹配生成参考，训练专家并向深度学生蒸馏 | 项目页展示 G1 实机跑酷 |
| [SuperMimic Parkour](../entities/supermimic-parkour.md) | 世界模型训练跑酷跟踪 | 社区实现使用 PHP 动作和地形数据；策略通过世界模型训练 | 仓库报告仿真结果，尚未据此确认真机效果 |

已核实的直接关联是 **SuperMimic Parkour 使用 PHP 动作数据，并受 SuperMimic 启发**。ACP 与其余工作可作为不同方法对照；现有资料不足以证明某个 ACP 与 SuperMimic 的组合实现。

```mermaid
flowchart TB
  php["PHP 动作与地形数据"] --> parkour["SuperMimic Parkour 社区实现"]
  mimic["SuperMimic 世界模型方法"] -->|"方法启发"| parkour
  acp["ACP 接触规划与全身控制"]
```

## 截图核验边界

触发本次整理的截图标有“ACP + super mimic”，画面还显示 `php_pretrained` 和预测左右脚的标注。但未找到该视频原帖、作者说明或对应代码，无法确认其采用了上述哪套实现，也不能把画面中参数当作论文实验结果。

## 工程实践

- **检查推理接口。** ACP 的接触规划器预测接下来 1.5 秒、9 个身体部位的接触；PHP 的学生在运行时读深度和本体。SuperMimic 的可微世界模型用于优化跟踪器，训练成本表不能当作部署时长。
- **区分数据继承与验证。** PHP 公开动作匹配链；社区 SuperMimic Parkour 用该链的数据，再在仿真中训练和回放，不能继承 PHP 的真机结果。
- **优先作同任务对照。** ACP 看组合地形、接触预测和控制消融，SuperMimic 看动作跟踪与训练预算，PHP 看连续跑酷与真机展示。对比时记录各自论文和源码版本。

## 局限

公开研究的任务、机器人接口和成功定义不同。这里的证据范围是各自已发布的方法与实现；截图原始视频的归属保留为独立的待考证事项。

## 关联页面

- [ACP 接触规划](../entities/paper-acp-humanoid-mobility.md)
- [SuperMimic](../entities/paper-supermimic.md)
- [PHP](../entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md)
- [SuperMimic Parkour](../entities/supermimic-parkour.md)

## 参考来源

- [Perceptive Humanoid Parkour: Chaining Dynamic Human Skills via Motion Matching（arXiv:2602.15827）](../../sources/papers/php_parkour_arxiv_2602_15827.md)

- [一手资料归档](../../sources/papers/supermimic_arxiv_2610_28480.md)

- [ACP 论文归档](../../sources/papers/acp_arxiv_2610_31608.md) · [项目页](../../sources/sites/acp-attention-based-contacts.md)
- [SuperMimic 实体与原文入口](../entities/paper-supermimic.md)
- [PHP 源码归档](../../sources/repos/php_parkour.md) · [项目页](../../sources/sites/php-parkour-github-io.md)
- [SuperMimic Parkour 仓库归档](../../sources/repos/supermimic-parkour.md)

## 推荐继续阅读

- [ACP 官方项目页](https://leggedrobotics.github.io/ACP/) · [SuperMimic 官方项目页](https://supermimic.github.io/)
- [PHP 项目页](https://php-parkour.github.io/) · [SuperMimic Parkour 社区仓库](https://github.com/yhx1203/supermimic_parkour)
### 四套地形感知／跑酷实现怎么分

| 实现 | 训练中的地形或参考接口 | 不应混同 |
| --- | --- | --- |
| [InstinctMJ SuperMimic](../entities/instinctmj-supermimic.md) | 深度逐步渲染或预测深度 latent；另有 AMP 目标跑酷任务 | 历史跟踪成功率不是 AMP 跑酷成绩 |
| [SuperMimic Parkour](../entities/supermimic-parkour.md) | PHP 动作与地形上的可微跟踪训练 | README 跨越视频不是真机统计 |
| [TGI](../entities/terrain-grounded-imagination.md) | 显式可微地形查询加接触动力学预测 | G1 与 ANYmal-D 的后端和测试协议分别记录 |
| [SuperMimic-perceptive](../entities/supermimic-perceptive.md) | 仿真真值高程图的冻结共享 AE | 没接真实深度与在线地图，不能作真机部署结论 |

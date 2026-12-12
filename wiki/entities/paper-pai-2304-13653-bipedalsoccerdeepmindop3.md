---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2304.13653"
summary: "两阶段学习让小型 OP3 人形在 1 对 1 足球中复用踢球与起身技能，并把同一策略从仿真迁移到真机。"
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/pai-audit-2304-13653.md
sources:
  - ../../sources/papers/pai-audit-2304-13653.md
  - ../../sources/papers/pai_awesome_2304_13653_bipedal-soccer-deepmind-op3.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# 双足机器人灵活足球技能 | Learning Agile Soccer Skills for a Bipedal Robot with Deep Reinforcement Learning

## 一句话定义

两阶段学习让小型 OP3 人形在 1 对 1 足球中复用踢球与起身技能，并把同一策略从仿真迁移到真机。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| KL | Kullback–Leibler Divergence | 蒸馏正则量 |
| DMPO | Distributional Maximum a Posteriori Policy Optimization | 文中策略训练算法 |

## 为什么重要

原文 Table 1 对比 OP3 脚本基线的走、转、起和踢，并另设 sim-to-real 定点测试；不要把基础技能加速百分比当作足球胜率。

## 核心机制（归纳）

先单训足球与起身的教师技能，然后按起身姿态集合为 1 对 1 自博弈策略选择蒸馏目标，用 KL 正则保留技能；训练模拟含系统辨识、随机化和扰动。

## 流程总览

```mermaid
flowchart LR
  A["单训足球和起身"]
  B["按姿态选择蒸馏目标"]
  C["仿真自博弈"]
  D["OP3 真机定点验证"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Tuomas Haarnoja、Ben Moran、Guy Lever、Sandy H. Huang 等（Google DeepMind、UCL 等） |
| arXiv | 2304.13653 |
| 原文 | [核对版本](https://arxiv.org/pdf/2304.13653v2) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

起身射门十秒定点测试，仿真 35/50 进球，真机 29/50；真机 50 回都能起身并踢到球。促成比分的能力与整体进球要分别报告。

## 与其他工作对比

原文 Table 1 对比 OP3 脚本基线的走、转、起和踢，并另设 sim-to-real 定点测试；不要把基础技能加速百分比当作足球胜率。

## 工程实践

复现先对齐 OP3 关节零点、动捕采样和球场边界；保留踢到球、进球、动作超期三种计数。25 ms 是名义控制间隔，原文报告实际经常不能按时出动作。

## 结论

两阶段学习让小型 OP3 人形在 1 对 1 足球中复用踢球与起身技能，并把同一策略从仿真迁移到真机。

- 复现时落实输入与协议：复现先对齐 OP3 关节零点、动捕采样和球场边界；保留踢到球、进球、动作超期三种计数。25 ms 是名义控制间隔，原文报告实际经常不能按时出动作。
- 对外引用分清证据口径：起身射门十秒定点测试，仿真 35/50 进球，真机 29/50；真机 50 回都能起身并踢到球。促成比分的能力与整体进球要分别报告。
- 不外推超出原文的结论：小型 OP3 且有外部动捕；球的反光标记会被遮挡、硬件会磨损，方法需要手工起身关键姿态，不是纯机载视觉或大型机器人结论。

## 局限与风险

小型 OP3 且有外部动捕；球的反光标记会被遮挡、硬件会磨损，方法需要手工起身关键姿态，不是纯机载视觉或大型机器人结论。

## 关联页面

- [方法入口](../tasks/humanoid-locomotion.md)
- [任务或方法入口](../methods/reinforcement-learning.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2304-13653.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2304_13653_bipedal-soccer-deepmind-op3.md)，仅保留索引来源。

## 推荐继续阅读

- [作者量化图表配套数据](https://zenodo.org/records/10793725)；不是策略训练源码或权重。
- [核对版本全文](https://arxiv.org/pdf/2304.13653v2)

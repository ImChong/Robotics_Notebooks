---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2502.03206"
summary: "同一全身策略执行站立、行走和跳跃，另训单脚跳策略，同时跟踪速度、步频、落脚和姿态等命令。"
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/pai-audit-2502-03206.md
sources:
  - ../../sources/papers/pai-audit-2502-03206.md
  - ../../sources/papers/pai_awesome_2502_03206_hugwbc-unified-humanoid-whole-body-c.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# HugWBC：可精细命令的人形全身控制 | A Unified and General Humanoid Whole-Body Controller for Versatile Locomotion

## 一句话定义

同一全身策略执行站立、行走和跳跃，另训单脚跳策略，同时跟踪速度、步频、落脚和姿态等命令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 全身控制 |
| PPO | Proximal Policy Optimization | 仿真策略优化 |
| DoF | Degrees of Freedom | 机器人自由度 |

## 为什么重要

与只输入底座速度的跟踪器相比，HugWBC 暴露更多行为命令；与直接播放上身参考轨迹相比，上身干预训练强调下身对外来命令的平衡适应。

## 核心机制（归纳）

行为与任务命令分别定义，足端轨迹通过相位和多项式描述。非对称演员–评论家用 PPO 与镜像损失训练；敏捷环境组扩速度，干预组用逐步扩大的上身噪声训练鲁棒性。

## 流程总览

```mermaid
flowchart LR
  A["输入步态与任务命令"]
  B["构建足端相位参考"]
  C["仿真非对称 PPO 训练"]
  D["分开检查单命令与耦合"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Yufei Xue、Wentao Dong、Minghuan Liu 等 |
| arXiv | 2502.03206 |
| 原文 | [核对版本](https://arxiv.org/pdf/2502.03206v3) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

Table III 做单命令跟踪：走路时低速纵向误差 0.030 m/s、高速 0.216 m/s，其他命令固定默认值；Table IV 比较训练干预，另有 H1 真机展示。

## 与其他工作对比

与只输入底座速度的跟踪器相比，HugWBC 暴露更多行为命令；与直接播放上身参考轨迹相比，上身干预训练强调下身对外来命令的平衡适应。

## 工程实践

为 H1 明确命令单位和参考范围，按附录先做单变量跟踪与失步记录，再用二维热图检查命令耦合。论文的策略运行 50 Hz，不能等同于电机环。

## 源码运行时序图

[固定提交入口](https://github.com/Sage-PhysicalAI/HugWBC/blob/eb831af76ea70ebe5d435786b3bbebee13c75bbd/legged_gym/scripts/play.py)：公开脚本是 Isaac Gym 播放；根目录未见统一许可证，子目录各自带 LICENSE。不等同于 H1 真机部署实现。 本次静态核对，未执行训练、仿真或硬件。

```mermaid
sequenceDiagram
  participant E as 评估入口
  participant S as 仿真环境
  participant M as 策略
  E->>S: 读取任务配置并建立单环境
  E->>M: 恢复 PPO runner 权重
  loop 闭环评估
    S-->>M: 新观测
    M->>E: 用观测及 critic_obs 调用推理
    E->>S: env.step 推进仿真并更新命令
  end
```

## 结论

同一全身策略执行站立、行走和跳跃，另训单脚跳策略，同时跟踪速度、步频、落脚和姿态等命令。

- 复现时落实输入与协议：为 H1 明确命令单位和参考范围，按附录先做单变量跟踪与失步记录，再用二维热图检查命令耦合。论文的策略运行 50 Hz，不能等同于电机环。
- 对外引用分清证据口径：Table III 做单命令跟踪：走路时低速纵向误差 0.030 m/s、高速 0.216 m/s，其他命令固定默认值；Table IV 比较训练干预，另有 H1 真机展示。
- 不外推超出原文的结论：高速度和命令边界显著降低正交性；H1 腰部只有一自由度，不能把结果直接外推到不同自由度机型，也不证明任意组合稳定。

## 局限与风险

高速度和命令边界显著降低正交性；H1 腰部只有一自由度，不能把结果直接外推到不同自由度机型，也不证明任意组合稳定。

## 关联页面

- [方法入口](../tasks/humanoid-locomotion.md)
- [任务或方法入口](../methods/reinforcement-learning.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2502-03206.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2502_03206_hugwbc-unified-humanoid-whole-body-c.md)，仅保留索引来源。

## 推荐继续阅读

- [核对版本全文](https://arxiv.org/pdf/2502.03206v3)
- [官方源码](https://github.com/Sage-PhysicalAI/HugWBC)

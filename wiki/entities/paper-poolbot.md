---
type: entity
project_id: poolbot
arxiv: "2612.01696"
project: https://alice-in-oven.github.io/PoolBot/
code: https://github.com/Alice-in-oven/PoolBot
tags: [paper, pku, humanoid, loco-manipulation, reinforcement-learning]
status: complete
updated: 2026-12-05
summary: "PoolBot 把击球和站位联合规划，用行走策略到位后复检，再由残差策略执行击球；模拟 G1 清空 405/512 局。"
original:
  - ../../sources/papers/poolbot_arxiv_2612_01696.md
sources:
  - ../../sources/papers/poolbot_arxiv_2612_01696.md
  - ../../sources/sites/poolbot.md
  - ../../sources/repos/poolbot.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/reinforcement-learning.md
---
# PoolBot：能走位并打完整局台球的人形机器人 / PoolBot: A Humanoid Robot for Playing Complete Racks of Pool

## 一句话定义

PoolBot 在 Isaac Lab 中用 Unitree G1 模型打简化规则的台球：联合选择击球和站位，到位后按实到骨盆姿态复检，再用残差控制完成击球。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IK | Inverse Kinematics | 检查站位是否能完成挥杆 |
| RL | Reinforcement Learning | 分别训练行走和击球控制 |
| PPO | Proximal Policy Optimization | 论文使用的策略训练算法 |
| PD | Proportional-Derivative | 仿真关节控制方式 |

## 为什么重要

[移动操作](../tasks/loco-manipulation.md) 不只是走到台边：要选出身体能执行的球路，留出球杆与台边、其他球的间隙，并在实际到位有偏差时修正规划。单次击球很准也不意味着整局可靠。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 北京大学计算机学院 |
| 作者 | Haotian Meng、Ting Huang、Mingju Gao、Hao Tang |
| 原文 | [arXiv:2612.01696v1](https://arxiv.org/html/2612.01696v1)，2026-12-01 |
| 平台 | 仿真 Unitree G1；Isaac Lab 2.1.1 / Isaac Sim 4.5，控制 50 Hz、物理 200 Hz |

## 核心原理

1. **联合规划。** 从仿真器读球位，枚举进球和安全球。先筛可到达、挥杆不碰台且不碰其他球的站位，再用含出球方向和速度误差的蒙特卡洛模拟排序。
2. **先到位再复检。** 行走策略追踪平面目标位姿。到达后用实到骨盆姿态重新验证，不可行则重新选球路和站位。
3. **先有参考动作，再学残差。** IK 驱动的脚本把杆头送到接触位置，采用最小加加速度轨迹推进；在此基础上用 [强化学习](../methods/reinforcement-learning.md) 调整腰和右臂，腿部保持冻结的行走策略并叠加小残差。第二阶段抑制接触瞬间的横向杆尖运动。
4. **每杆闭环更新。** 待球停止后读回球局，机器人不重置，继续规划下一杆。

```mermaid
flowchart TD
  A["球位与机器人位姿"] --> B["枚举进球与安全球"]
  B --> C["筛选站位和挥杆几何"]
  C --> D["在出球误差下模拟并排序"]
  D --> E["行走到目标站位"]
  E --> F{"实到骨盆姿态复检通过？"}
  F -->|否| A
  F -->|是| G["脚本击球加关节残差"]
  G --> H["等待球稳定并判定局面"]
  H -->|继续| A
  H -->|结束| I["记录整局结果"]
```

## 源码运行时序图

以 [官方固定版本的 `scripts/play.py`](https://github.com/Alice-in-oven/PoolBot/blob/3304f6880504e5b3c6db6a0c18b749951e193755/scripts/play.py) 为准。当前入口先启动 Isaac Lab，再加载游戏配置、三个策略检查点以及带前臂球杆的 G1 场景。进入仿真后由 `Game.step()` 推进各局状态，退出时先保存结果。旧版 `eval_heldout.sh` 并非当前版本入口。

```mermaid
sequenceDiagram
  participant P as scripts/play.py
  participant I as Isaac Lab
  participant G as Game.step
  participant R as 规划器
  P->>I: 启动仿真并初始化 G1 与球桌
  P->>G: 传入三份演员权重和有种子的布局
  loop 直到所有局结束
    P->>G: 推进控制步
    G->>R: 按当前球位选球路及站位
    G->>I: 走位并从实到姿态复检后执行击球
    I-->>G: 返回物理状态并检测球稳定
  end
  G-->>P: 返回分局结果和逐杆记录
  P->>P: 写入 result.json 与 shots.json，有轨迹则写 trajectory.npz
```

## 工程实践与评测

| 指标或对照 | 论文结果 | 适用范围 |
|---|---:|---|
| 清空八球 | 405/512（79.1%） | 留出布局 512–1023；命中全部目标球且不丢白球 |
| 出球方向 / 速度中位绝对误差 | 0.10° / 5.2 mm/s | 4,096 个单杆测试起始状态；误差在有效击球中统计 |
| 移除规划阶段的运动学筛选 | 285/512（55.7%） | 保留到位后二次检查 |
| 不带出球误差给候选排序 | 403/512（78.7%）；进球尝试成功率 82.0% 对 90.8% | 主要影响击球效率，并未显著改变清台率 |
| 理想发射 / 理想发射叠加实测发射误差 | 93.2% / 92.6% | 无机器人，直接设定球速；不能重现杆头把白球抵在台边的接触 |

## 对比与局限

- 相比只用脚本击球，残差让闭环更准确；相比只学最终出球奖励，脚本先提供能稳定触球的轨迹。论文不证明任意桌具或硬件上的泛化。
- 99 局因丢白球结束，其中 56 局出现在白球靠近台边、向台边击打的情况。直接改白球初速度的仿真对照漏掉了真实接触序列中的夹球现象。
- 所有数据来自仿真真值和简化规则，无开球、可任意顺序进球、无对手；球杆固定于右前臂，只击白球中心，无真机或视觉闭环验证。
- 已公开 MIT 训练与整局评测代码、仿真配置和结果记录；[官方模型归档](https://huggingface.co/whatever2003/PoolBot/tree/43bad13af749b310ebec77c9922f268ecbc81a9d) 列出三份权重与两份击球起始状态。官方整局复现依赖 NVIDIA GPU、Isaac Sim 4.5.0、Isaac Lab 2.1.1；公开不等于本次已复跑。见[官方仓库归档](../../sources/repos/poolbot.md)。

## 结论

对这种需要先走位再精细用工具的长任务，可执行的规划比孤立的动作精度更重要。

- 先做候选运动学筛选，实际到位后再复核。
- 分开报告单次动作误差、整局成功和失败事件。
- 用成对布局做模块消融，优先建模会触发不可逆失败的接触。
- 较早版本的 CPU 接口检查不等于当前版本的 GPU 整局复现实验。先用少量布局核对记录，再跑四个 128 局批次。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [强化学习](../methods/reinforcement-learning.md)

## 参考来源

- [论文全文归档](../../sources/papers/poolbot_arxiv_2612_01696.md)
- [官方项目页](../../sources/sites/poolbot.md)
- [官方仓库](../../sources/repos/poolbot.md)
- [官方预训练策略与起始状态](https://huggingface.co/whatever2003/PoolBot/tree/43bad13af749b310ebec77c9922f268ecbc81a9d)

## 推荐继续阅读

- [原文 §4.5–4.6 与附录 C](https://arxiv.org/html/2612.01696v1)

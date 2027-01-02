---
type: entity
tags: [paper, humanoid, rl, motion-control, body-system-stack, cmu]
status: complete
updated: 2027-01-02
arxiv: "2403.04436"
venue: curated
summary: "H2O 的完整名字是 Human-to-Humanoid。它要解决的问题很直接：能不能让一个人通过自己的身体动作，实时驱动一个人形机器人做全身动作，而不是只控制手臂或轮式底盘。"
related:
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ./paper-immersive-social-vr-llm-humanoids.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ./awesome-physical-ai-natnew.md
sources:
  - ../../sources/repos/human2humanoid-lecar.md
  - ../../sources/papers/humanoid_rl_stack_07_learning_human_to_humanoid_real_time_whole_body.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
original:
  - ../../sources/papers/humanoid_rl_stack_07_learning_human_to_humanoid_real_time_whole_body.md
authors:
  - "Tairan He"
  - "Zhengyi Luo"
  - "Wenli Xiao"
  - "Chong Zhang"
  - "Kris Kitani"
  - "Changliu Liu"
  - "Guanya Shi"
---

# Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation

**Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation** 收录于 [具身智能研究室 · 42 篇 humanoid RL 运动控制长文](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA) **第 07/42** 篇，归类为 **01 数据 · 重定向 · 遥操作**。

> 署名核对（2027-01-02）：[arXiv:2403.04436v1 作者元数据](https://arxiv.org/abs/2403.04436v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

H2O 的完整名字是 Human-to-Humanoid。它要解决的问题很直接：能不能让一个人通过自己的身体动作，实时驱动一个人形机器人做全身动作，而不是只控制手臂或轮式底盘。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |

## 为什么重要

- 在 [人形 RL 身体系统栈](../overview/humanoid-rl-motion-control-body-system-stack.md) 中属于 **01 数据 · 重定向 · 遥操作**（#07/42）。
- H2O 的完整名字是 Human-to-Humanoid。它要解决的问题很直接：能不能让一个人通过自己的身体动作，实时驱动一个人形机器人做全身动作，而不是只控制手臂或轮式底盘。
- 这篇论文放在 HumanX 和 HDMI 后面很合适。HumanX / HDMI 关心的是从人类视频里生产可训练的交互技能，H2O 则更进一步，把“人类动作到机器人身体”的转换做成实时遥操作系统。
- 它的关键不只是 pose retargeting，而是把数据、仿真和真机控制接成一条闭环。

## 流程总览

```mermaid
flowchart LR
    AMASS["AMASS 人体动作数据集"]
    FIT["SMPL 形状拟合 (优化 beta') + 逆运动学重定向到 H1 (12 关节匹配)"]
    PRIV["特权模仿策略 (无域随机化) 在仿真中跟踪全部重定向动作"]
    CLEAN["剔除跟踪失败的序列, 得到可行动作数据集"]
    TRAIN["Isaac Gym 中训练 sim-to-real 模仿策略 (域随机化, 仅用真实可得状态)"]
    CAM["RGB 相机 + 3D 人体姿态估计器"]
    GOAL["实时模仿目标 (8 个参考关键点)"]
    POL["模仿策略输出 19 维关节目标 -> PD 控制器"]
    ROBOT["人形机器人 H1"]
    AMASS --> FIT
    FIT --> PRIV
    PRIV --> CLEAN
    CLEAN --> TRAIN
    CAM --> GOAL
    GOAL --> POL
    TRAIN --> POL
    POL --> ROBOT
```

图依据：论文 §IV Retargeting, §V Policy Training / Fig.4

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 07/42 |
| 系统栈层 | 01 数据 · 重定向 · 遥操作 |
| 机构 | CMU |
| 出处 | curated |
| 链接 | <https://human2humanoid.com/> |

## 核心机制（归纳）

### 1）策展导读要点

H2O 的完整名字是 Human-to-Humanoid。它要解决的问题很直接：能不能让一个人通过自己的身体动作，实时驱动一个人形机器人做全身动作，而不是只控制手臂或轮式底盘。

### 2）策展导读要点

这篇论文放在 HumanX 和 HDMI 后面很合适。HumanX / HDMI 关心的是从人类视频里生产可训练的交互技能，H2O 则更进一步，把“人类动作到机器人身体”的转换做成实时遥操作系统。

### 3）策展导读要点

它的关键不只是 pose retargeting，而是把数据、仿真和真机控制接成一条闭环。

### 4）策展导读要点

论文先从 AMASS 这类人体动作数据出发，经过 SMPL 到 Unitree H1 的重定向，再用 privileged motion imitator 过滤掉机器人动力学上不可执行的动作，形成 feasible motion dataset。之后再训练只依赖真实部署时可获得状态的 imitator，让机器人在真实世界里跟随人体动作。

## 结论

**H2O 把「人类动作 → 机器人身体」从离线重定向做成了实时全身遥操作系统：关键不在 pose retargeting 本身，而在把数据、仿真与真机控制接成一条闭环。**

- 真正起作用的是 **可行性过滤**：AMASS → SMPL → Unitree H1 重定向后，用 privileged motion imitator 剔除机器人动力学上不可执行的动作，形成 **feasible motion dataset**，再训练只依赖部署可得状态的 imitator。
- 目标设定是 **全身而非局部**：驱动整个人形身体做动作，而不是只控制手臂或轮式底盘——这也是它比一般遥操作更难的原因。
- 在同栈里的位置很清楚：HumanX / HDMI 解决「从人类视频生产可训练交互技能」，H2O 更进一步把这条转换做成 **实时系统**。
- 边界：重定向 / 遥操作不是训练前脚本，参考质量上限往往早于 RL 策略决定；本页为策展编译，量化 benchmark 与实机指标以原文 / 项目页为准。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as train_hydra.py
  participant B as Hydra 配置
  participant C as H1 模拟环境
  participant D as 学习 runner
  A->>B: 组合 config_teleop 和任务覆盖
  A->>C: 据任务配置创建环境
  A->>D: 创建并配置训练器
  D->>C: 采样动作并读取训练观测
  D->>D: 用 rollout 进行策略更新
```

以论文团队公开的 OmniH2O 教师训练入口为例。

> 核对依据（2026-12-07）：[`LeCAR-Lab/human2humanoid@750f1fa0`](https://github.com/LeCAR-Lab/human2humanoid/tree/750f1fa052641f0fde43669d50cb4e407dabe6c8) 的 [`README.md`](https://github.com/LeCAR-Lab/human2humanoid/blob/750f1fa052641f0fde43669d50cb4e407dabe6c8/README.md)、[`legged_gym/legged_gym/scripts/train_hydra.py`](https://github.com/LeCAR-Lab/human2humanoid/blob/750f1fa052641f0fde43669d50cb4e407dabe6c8/legged_gym/legged_gym/scripts/train_hydra.py)。

## 常见误区

1. 重定向/遥操作不是「训练前脚本」——参考质量上限往往 **早于** RL 策略决定。

## 实验与评测

- 本页在公众号/survey **策展编译**基础上补充机制归纳；**量化 benchmark、消融与实机指标以原文 PDF / 项目页为准**（链接见 [参考来源](#参考来源)）。
- 与同栈姊妹篇对照时，请回到对应 **技术地图 / 42 篇栈 / BFM 地图 / VLN 地图** 总览中的实验段落。

## 与其他页面的关系

- 总框架：[humanoid-rl-motion-control-body-system-stack.md](../overview/humanoid-rl-motion-control-body-system-stack.md)
- AMP 姊妹篇：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)
- 语音高层 locomotion（非全身动捕）对照：[Immersive Social VR+LLM](./paper-immersive-social-vr-llm-humanoids.md)
- 原始 source：[humanoid_rl_stack_07_learning_human_to_humanoid_real_time_whole_body.md](../../sources/papers/humanoid_rl_stack_07_learning_human_to_humanoid_real_time_whole_body.md)

## 工程实践

区分教师可用的特权观测与学生上线后可用的传感器状态，记录使用了哪套 checkpoint 与目标轨迹。

## 局限

论文的实机迁移依赖演示、动作重定向和本体的观测接口。推广到其他机器人需要复查这些条件。

## 关联页面

- [模仿学习](../methods/imitation-learning.md)：对照示范数据与策略训练。
- [GMR 动作重定向](../methods/motion-retargeting-gmr.md)：对照跨本体运动映射。

## 参考来源

- [OmniH2O 官方实现](../../sources/repos/human2humanoid-lecar.md)

- [humanoid_rl_stack_07_learning_human_to_humanoid_real_time_whole_body.md](../../sources/papers/humanoid_rl_stack_07_learning_human_to_humanoid_real_time_whole_body.md) — 42 篇栈策展摘录
- [humanoid_rl_stack_42_catalog.md](../../sources/papers/humanoid_rl_stack_42_catalog.md) — 总表
- [wechat_embodied_ai_lab_humanoid_rl_motion_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md) — 微信公众号编译导读
- 原始抓取：[wechat_humanoid_rl_42_survey_2026-05-26.md](../../sources/raw/wechat_humanoid_rl_42_survey_2026-05-26.md)
- [arXiv PDF](https://arxiv.org/pdf/2403.04436)：已通读方法部分（实验与附录以略读为准）：§I 引言、§IV Retargeting、§V Whole-Body Teleoperation Policy Training

## 推荐继续阅读

- [42 篇 RL 运动控制（微信公众号）](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA)
- [19 篇 AMP 运动先验姊妹篇](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w)

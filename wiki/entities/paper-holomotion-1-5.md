---
type: entity
status: complete
updated: 2026-12-02
project_id: holomotion-1-5
arxiv: "2611.39976"
code: https://github.com/HorizonRobotics/HoloMotion
code_scope: holomotion/scripts/training/train_holomotion_1_5.py
project_distinction: "HoloMotion-1.5 独立技术报告和三阶段残差专家训练入口，区分 HoloMotion-1 与 HoloMotion-2。"
tags: [paper, humanoid, motion-tracking, horizon-robotics, mixture-of-experts]
original:
  - ../../sources/papers/holomotion_1_5_arxiv_2611_39976.md
sources:
  - ../../sources/papers/holomotion_1_5_arxiv_2611_39976.md
  - ../../sources/repos/holomotion-1-5.md
  - ../../sources/sites/holomotion-1-5.md
related:
  - ../methods/whole-body-motion-tracking.md
  - ../methods/reinforcement-learning.md
  - ./holomotion.md
  - ./paper-supermimic.md
summary: "地平线 HoloMotion-1.5 用共享通才、并行残差专家、全局路由三阶段训练 406.1M 参数的人形全身跟踪策略，从准备好的 G1 参考开始计 83 活跃 GPU 小时。"
---

# HoloMotion-1.5：用不到 100 GPU 小时训练人形运动跟踪 MoE（Training a 0.4B MoE Transformer for Humanoid Motion Tracking on 10,000+ Hours of Data within 100 GPU-Hours）

## 一句话定义

先训练并冻结共享跟踪器，再分组并行训练残差专家，最后让只读参考动作的全局路由器每步选两个专家，修正 Unitree G1 的全身关节目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoE | Mixture of Experts | 按参考动作稀疏选择的专家库 |
| MPKPE | Mean Per-Keypoint Position Error | MotionChallenge 的关键点空间误差 |
| MPJPE | Mean Per-Joint Position Error | HumanTracker 在该协议中的关节姿态误差指标 |
| PD | Proportional–Derivative | 控制目标位置的低层子步 |
| IK | Inverse Kinematics | 人体动作重定向到目标机器人的求解 |

## 为什么重要

规模扩展并不要求所有专家同时参与每一步想象更新。分组训练让不同数据分片并行练习，同时共享基础控制能力；部署时用固定数量的专家，活跃计算量远小于整库规模，但整库仍要驻留。

## 核心机制

| 项目 | 信息 |
|---|---|
| 机构 | 地平线（Horizon Robotics） |
| 作者 | Yucheng Wang、Min Du、Liu Liu、Zhizhong Su |
| 原文版本 | arXiv:2611.39976v2（2026-12-01） |

- **共享通才：** 先用六个动作库训练一个共享控制器，利用学习的动力学模型支持想象更新；使用 150K 步检查点作为专家阶段的冻结初始化。
- **残差专家：** 扩展至七个动作库，按目录切成 32 组，每组 32 个专家；训练由稠密路由逐步退火至硬 Top-2。不是 1,024 个专家一起对每一步算前向。
- **全局路由与残差门控：** 合并专家库，蒸馏各组路由后训练全局路由，再固定专家和路由仅拟合残差强度。路由与门控只读未来参考；共享路径与选中的残差专家仍读策略状态。
- **规模与接口：** §3.4 报告 **406.1M 总参数 / 4.23M 每控制步参与计算**，FP32 全库约 1.62 GB。最近 8 个观测帧映射至 29 关节目标，双仿真设置下用 50 Hz 策略与每步 4 个 5 ms 显式 PD 子步。

## 流程总览

```mermaid
flowchart LR
    data["光学动捕、遥操作、视频动作"] --> refs["HoloSMPL 与 HoloRetarget / 已发布 G1 参考"]
    refs --> pages["压缩参考页和异步加载"]
    pages --> shared["阶段 1：训练共享通才并冻结"]
    pages --> groups["阶段 2：32 组并训残差专家"]
    shared --> groups
    groups --> bank["合并专家库"]
    bank --> route["阶段 3：蒸馏后训练全局路由，再拟合门控"]
    route --> exec["每步共享通才加两条残差，输出 29 关节目标"]
```

## 评测结果与对比

| 评测轨道 | 论文结果 | 口径 |
|---|---:|---|
| HumanTracker | 90.36%（2,259/2,500）完成 | 全部留出；在作者截至 2026-11-27 比较中，不使用全局位姿输入的策略里最高。使用模拟全局 XY/航向的 Humanoid-GPT 为 90.76%，属不同输入条件 |
| MotionChallenge LAFAN1 | 25.88 mm，较该表先前最佳低约 53% | 完整动作、不提前终止、仅 XY 对齐；40 段中完成 28 段，MimicLite 完成 33 段 |
| MotionChallenge BONES-SEED | 17.66 mm，较该表先前最佳低约 36% | 同一完整动作 XY 对齐误差口径；与 LAFAN1 一样，其发布的 G1 参考纳入第二阶段，不能以此衡量独立留出泛化 |

这三个是指定协议、指定指标下的对照，不代表任意误差、完成率或实机评测都排名第一。

## 结论

把通才的训练、各组残差的训练与全局路由拆开，可在固定每步活跃专家数的同时扩展参考目录。复核优先对齐参考准备成本、独立帧覆盖与评测停止条件，再比较训练效率和泛化。

## 工程实践

- **训练预算：** 从已准备的参考开始，表 5 是 **83.00 活跃 / 89.62 trainer GPU 小时**。活跃成本为 16 通才 + 64 专家 + 1 路由 + 2 门控；32 块专家 GPU 并发时活跃关键路径约 21 小时。数据准备、worker 设置、调度与评测均不计入上述两种口径；不能称为单卡 21 小时全流程。
- **数据预算：** 第二阶段参考目录 10,103.5 小时，包含从 OmniHuMo 准备的 6,826.9 小时。表 1 记录进入 rollout 的独立参考帧 80.61M、约 448 小时（50 Hz），是合格参考的 4.4%；目录容量不等于遍历完整语料。
- **运行边界：** 发布 v1.5.0 权重、阶段训练、评测与导出入口。复训需自备符合 manifest 的 G1 参考分片、双评测场景和校准清单；没有把异质数据源表述为一个可匿名下载的完整训练数据包。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant C as train_holomotion_1_5
    participant R as holomotion_1_5 runner
    participant A as assemble_holomotion_1_5_bank
    participant E as eval_reference_policy
    C->>R: generalist，校验 manifest 与仿真配置
    R-->>C: 共享训练检查点和 policy 导出
    loop 32 个独立训练组
        C->>R: specialist，传入冻结共享 policy 和本组 manifest
        R-->>C: 该组 policy 导出
    end
    C->>A: 传共享 policy 与 32 组导出
    A-->>C: expert-bank.pt
    C->>R: router，传专家库、共享训练检查点和校准参考
    R-->>C: router/checkpoint_final.pt
    C->>R: gate，继承路由训练检查点并固定专家与路由
    R-->>C: checkpoint_final.policy.pt
    C->>E: 操作者交付导出策略，运行三套基准
```

图是可分别启动的命令步骤，不表示一个命令会自动调度 32 张卡。调用链已查 [固定源码与训练指南](../../sources/repos/holomotion-1-5.md)，本次未运行 GPU 训练或机器人。

## 局限与风险

- 宏观计算预算不覆盖重定向、数据制备与评测。学习动力学在冲击和支撑切换附近的梯度可能与真实仿真器不同。
- 论文 v2 新增 Jetson Orin NX 部署观察，其中策略 1.25 ms 中位、1.32 ms p99 是 **v1.4.1** 的 500 步检查，不是 v1.5 策略延迟或整条真机链路。
- 三个跟踪结果均为仿真协议；HoloMotion-1 的真机例子不能挪作本版本的独立真机评测。

## 关联页面

- [全身运动跟踪](../methods/whole-body-motion-tracking.md)：控制接口和跟踪指标。
- [强化学习](../methods/reinforcement-learning.md) · [SuperMimic](./paper-supermimic.md)：想象更新和仿真轨迹。
- [HoloMotion 项目与初代报告](./holomotion.md)：早期全身跟踪与稀疏命令系列的家族入口。

## 参考来源

- [v2 论文通读归档](../../sources/papers/holomotion_1_5_arxiv_2611_39976.md)
- [官方源码和可执行入口](../../sources/repos/holomotion-1-5.md) · [站点、权重与评测链接](../../sources/sites/holomotion-1-5.md)

## 推荐继续阅读

- [arXiv v2 全文](https://arxiv.org/html/2611.39976v2)：优先看表 1 的真实采样覆盖、表 2–4 的评测口径与表 5 的训练计算账单。

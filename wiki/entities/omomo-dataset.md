---
type: entity
title: OMOMO（人–物交互动捕数据集）
tags: [dataset, mocap, human-object-interaction, manipulation, smpl-h, stanford, siggraph-asia-2023]
summary: "Stanford SIGGRAPH Asia 2023 人–物交互数据集：15 物体、约 10 h 全身操纵 MoCap（物体运动 + SMPL-H 人体），常被 OmniRetarget / ResMimic 等用作 G1 loco-manipulation 重定向源。"
updated: 2026-12-11
status: complete
related:
  - ../concepts/motion-retargeting.md
  - ./omniretarget-dataset.md
  - ./paper-hrl-stack-03-omniretarget.md
  - ./holosoma.md
  - ./amass.md
  - ./lafan1-dataset.md
  - ../comparisons/humanoid-reference-motion-datasets.md
sources:
  - ../../sources/papers/omomo_arxiv_2309_16237.md
  - ../../sources/repos/omomo_release.md
  - ../../sources/papers/omniretarget_arxiv_2509_26633.md
original:
  - ../../sources/papers/omomo_arxiv_2309_16237.md
---

# OMOMO（Object Motion Guided Human Motion Synthesis）

## 一句话定义

**OMOMO** 是 Li et al.（Stanford，SIGGRAPH Asia 2023）发布的人–物交互（HOI）**动捕数据集与合成代码**：以 **物体运动序列为条件** 生成/记录人类全身操纵行为。公开集含 **15 类物体、约 10 小时** 交互动作，每条含 3D 物体几何、物体轨迹与人类全身姿态（论文使用 MoSh++ 拟合 SMPL-X，发布代码还需要 SMPL-H 模型文件）。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OMOMO | Object MOtion guided human MOtion synthesis | 物体运动引导的人体全身合成与数据集 |
| HOI | Human-Object Interaction | 人–物交互，操纵与接触丰富任务 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |
| SMPL-H | SMPL with Hands | 带手部参数的 SMPL 人体模型 |
| G1 | Unitree G1 Humanoid | 宇树教育科研人形实验平台 |
| WBT | Whole-Body Tracking | 全身关节/根轨迹跟踪类 RL 任务 |
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |

## 为什么重要

- **loco-manipulation 上游**：与纯行走库不同，OMOMO 强调 **持物、推拉、搬运** 等物体耦合动作，是 [OmniRetarget](./paper-hrl-stack-03-omniretarget.md) HF 数据集 `robot-object/`（3.0 h）的主要来源。
- **工程样板数据**：[holosoma](./holosoma.md) 提供 `demo_omomo_wb_tracking.sh`，串联下载 → 重定向 → WBT 训练。
- **多工作共用**：ResMimic、VisualMimic 等在 GMT / 跟踪阶段与 [AMASS](./amass.md) 并列使用 OMOMO 扩充分布。

## 核心信息

| 字段 | 内容 |
|------|------|
| 规模 | 15 物体 · 约 **10 h** |
| 表示 | 物体几何 + 物体运动 + 人体全身姿态 |
| 代码 | <https://github.com/lijiaman/omomo_release> |
| 项目页 | <https://lijiaman.github.io/projects/omomo/> |
| 论文 | arXiv:[2309.16237](https://arxiv.org/abs/2309.16237) |

## 流程总览（机器人侧典型用法）

```mermaid
flowchart LR
  omomo[OMOMO 人体 HOI MoCap]
  ret[重定向引擎<br/>OmniRetarget / GMR / holosoma]
  ref[机器人参考轨迹]
  wbt[WBT / RL 跟踪训练]
  omomo --> ret --> ref --> wbt
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as test_omomo.sh
  participant T as 手部 Trainer
  participant D as 动作数据集
  participant H as 第一阶段模型
  participant B as 全身 Trainer
  U->>T: 启用 run_whole_pipeline 并传入两阶段检查点
  T->>D: 读取对象运动、BPS 几何和掩码
  D->>T: 提供当前条件序列
  T->>H: 用对象条件采样手部关节轨迹
  H->>T: 返回手部运动
  T->>B: 调用 gen_fullbody_from_predicted_hand_foot
  B->>T: 返回合成的全身帧序列
  T->>T: 评估结果或生成可视化
```

以官方两阶段 OMOMO 采样示例为例。当前仓库目录实际拼作 scriprts，准备好模型和数据后以仓库实际路径定位脚本。

> 核对依据（2026-12-07，静态阅读）：[`lijiaman/omomo_release@e9d8c52f`](https://github.com/lijiaman/omomo_release/tree/e9d8c52f41866ed0c07ac574cb8f7f9424b6d1e7) 的 [`scriprts/test_omomo.sh`](https://github.com/lijiaman/omomo_release/blob/e9d8c52f41866ed0c07ac574cb8f7f9424b6d1e7/scriprts/test_omomo.sh)、[`trainer_full_body_manip_diffusion.py`](https://github.com/lijiaman/omomo_release/blob/e9d8c52f41866ed0c07ac574cb8f7f9424b6d1e7/trainer_full_body_manip_diffusion.py)、[`trainer_hand_foot_manip_diffusion.py`](https://github.com/lijiaman/omomo_release/blob/e9d8c52f41866ed0c07ac574cb8f7f9424b6d1e7/trainer_hand_foot_manip_diffusion.py)、[`manip/data/hand_foot_dataset.py`](https://github.com/lijiaman/omomo_release/blob/e9d8c52f41866ed0c07ac574cb8f7f9424b6d1e7/manip/data/hand_foot_dataset.py)。

## 工程实践

- 按物体位姿的时间轴对齐人体动作，并保留物体网格与关节轨迹的坐标系约定。训练未见对象上的验证应保留原文的对象划分，避免同一对象的近重复窗口跨入训练和测试。
- 若将合成人体轨迹转为机器人参考，独立验证重定向后的接触、穿透和执行器约束。原文的手部接触 F1 来自人体手点到物体网格的距离阈值。

## 常见误区或局限

- **不是机器人关节角**：与 [PHUMA](./dataset-bfm-phuma.md) 不同，OMOMO 主体为 **人体** 表示，上机前必须重定向并做动力学一致化。
- **依赖 SMPL 模型**：下载与可视化需注册 **SMPL-H / SMPL-X**；许可链条独立于代码仓库。
- **非官方镜像**：Hugging Face 上可见社区镜像（`snorfyang/omomo`），无 dataset card 与明确许可，不能替代官方仓库的下载与许可说明。
- **生成 vs 采集**：仓库同时含 **条件扩散合成** 代码；机器人研究通常消费 **已采集 MoCap 子集**，而非在线生成。

## 与其他页面的关系

- **下游重定向集**：[OmniRetarget 数据集](./omniretarget-dataset.md)（G1，`robot-object/` 来自 OMOMO）
- **重定向方法**：[OmniRetarget](./paper-hrl-stack-03-omniretarget.md)、[GMR](../methods/motion-retargeting-gmr.md)
- **OT 表面对应重定向**：[OTRetarget](./paper-otretarget.md)（arXiv:2609.36602）— 在 OMOMO 上报告机器人–物体交互 Jaccard **87%**、深度误差 **8.7 mm**（OmniRetarget 对照 28% / 29.3 mm）；属逐帧受约束 IK 的参考动作重定向，真机由下游 RL 全身策略执行；代码截至 2026-10-09 仍待发布
- **对照阅读**：[humanoid-reference-motion-datasets 对比](../comparisons/humanoid-reference-motion-datasets.md)

## 参考来源

- [一手资料归档](../../sources/papers/omomo_arxiv_2309_16237.md)

- [OMOMO 仓库归档](../../sources/repos/omomo_release.md)
- [OTRetarget 论文归档](../../sources/papers/otretarget_arxiv_2609_36602.md) — OMOMO 官方入口 vs 社区镜像边界
- Li et al., *Object Motion Guided Human Motion Synthesis*, ACM TOG / SIGGRAPH Asia 2023
- GitHub：<https://github.com/lijiaman/omomo_release>

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 延伸阅读，理解操作任务与工具接口。
- [Motion Retargeting](../concepts/motion-retargeting.md)
- [OmniRetarget 数据集](./omniretarget-dataset.md)
- [holosoma](./holosoma.md)
- [AMASS](./amass.md)
- [LaFAN1](./lafan1-dataset.md)

## 推荐继续阅读

- [OmniRetarget 项目页](https://omniretarget.github.io/) — OMOMO 物体交互重定向质量对比
- [ResMimic](./paper-resmimic.md) — AMASS + OMOMO 训练 GMT 先验的 loco-manipulation 范例

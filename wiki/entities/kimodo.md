---
authors:
  - "Davis Rempe"
  - "Mathis Petrovich"
  - "Ye Yuan"
  - "Haotian Zhang"
  - "Xue Bin Peng"
  - "Yifeng Jiang"
  - "Tingwu Wang"
  - "Umar Iqbal"
  - "David Minor"
  - "Michael de Ruyter"
  - "Jiefeng Li"
  - "Chen Tessler"
  - "Edy Lim"
  - "Eugene Jeong"
  - "Sam Wu"
  - "Ehsan Hassani"
  - "Michael Huang"
  - "Jin-Bey Yu"
  - "Chaeyeon Chung"
  - "Lina Song"
  - "Olivier Dionne"
  - "Jan Kautz"
  - "Simon Yuen"
  - "Sanja Fidler"
institutions: [nvidia]
type: entity
tags: [repo, paper, diffusion, motion-generation, humanoid, nvidia, unitree-g1, soma, smpl-x, text-to-motion, amp, motion-prior]
status: complete
updated: 2027-01-02
arxiv: "2603.15546"
related:
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../methods/motionbricks.md
  - ../methods/diffusion-motion-generation.md
  - ../methods/genmo.md
  - ./nvidia-sonic.md
  - ./soma-x.md
  - ../entities/protomotions.md
  - ../entities/gr00t-wholebodycontrol.md
  - ../entities/unitree-g1.md
  - ../concepts/motion-retargeting.md
  - ./ardy.md
  - ./paper-gentrack.md
  - ./paper-core.md
  - ./kimodo-cpp.md
  - ./motion-bricks-cpp.md
  - ./paper-motionbricks.md
original:
  - ../../sources/papers/kimodo_arxiv_2603_15546.md
sources:
  - ../../sources/repos/kimodo.md
  - ../../sources/repos/kimodo-cpp.md
  - ../../sources/sites/kimodo-project.md
  - ../../sources/papers/kimodo_arxiv_2603_15546.md
  - ../../sources/papers/humanoid_amp_survey_04_kimodo_scaling_controllable_human_motion_generat.md
  - ../../sources/papers/humanoid_amp_survey_19_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
summary: "Kimodo 是 NVIDIA 开源的运动学扩散模型：在约 700 小时 Rigplay 动捕上训练，两阶段 root/body 去噪器支持文本与全身/末端/2D 路径约束，覆盖 SOMA / G1 / SMPL-X，并提供 Benchmark、时间线 Demo 与 ProtoMotions / GEAR-SONIC 下游衔接。"
---

# Kimodo（可控人体与人形运动扩散）

**Kimodo**（**Ki**nematic **Mo**tion **D**iffusi**o**n）在 **运动学空间** 对骨架姿态序列做 **显式扩散去噪**：在约 **700 小时** [Bones Rigplay 1](https://bones.studio/datasets#rp01) 光学动捕上训练，输出可落在 **SOMA（somaskel77）、Unitree G1、SMPL-X** 等骨架；除自然语言外，支持全身关键帧、稀疏关节位姿、末端手/脚约束、2D 路点与稠密地面路径。

> 署名核对：[arXiv:2603.15546v1 原文](https://arxiv.org/html/2603.15546v1)（2027-01-02）。机构：英伟达（NVIDIA）。原文首页仅署 NVIDIA；Unitree 是应用机器人本体，不在论文归属中。

## 一句话定义

Kimodo 是文本与运动约束条件驱动的两阶段运动学扩散生成器，先预测根轨迹，再补全身体姿态。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| SMPL | Skinned Multi-Person Linear Model | 常见人体参数化模型与重定向源 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| AMASS | Archive of Motion Capture as Surface Shapes | 大规模统一人体动捕数据集 |
| GMR | General Motion Retargeting | 把人体/视频动作重定向为机器人可执行参考 |
| GPU | Graphics Processing Unit | 图形处理器，大规模并行仿真训练的算力基础 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |

## 为什么重要？

- **规模 + 可控**：公开 mocap 偏小长期限制文生运动的质量与约束精度；Kimodo 用大规模工作室数据支撑 **scaling 实验**，并把「导演式」关键帧编辑与扩散采样结合。
- **机器人演示数据上游**：G1 变体可 **快于遥操作** 生成人形参考轨迹，经 NPZ/CSV 导入 [ProtoMotions](./protomotions.md) 训练物理策略，或在 [GEAR-SONIC Demo](https://nvlabs.github.io/GEAR-SONIC/demo.html) 中与 [SONIC](./nvidia-sonic.md) 跟踪策略闭环演示。
- **可复现评测**：[Kimodo Motion Generation Benchmark](https://huggingface.co/datasets/nvidia/Kimodo-Motion-Gen-Benchmark) 覆盖文本与多类约束测试用例；SEED 训练变体便于与仅使用 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 的其他方法公平对比。

## Survey 坐标（策展索引）

### 在 AMP 运动先验专题 19 篇中

| 字段 | 内容 |
|------|------|
| 编号 | 04/19 |
| 分组 | 01 分布约束与先验组件化 |
| 索引来源 | [具身智能研究室 · AMP 运动先验专题长文](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w) |

策展导读直言：**不是机器人控制论文，但应该放在这里**——它代表「先验」在 **运动学生成层** 的 scaling 路线，回答「**参考从哪来**」；产出经 retarget + 跟踪/AMP 进真机，与 [AMP #01](./paper-amp-survey-01-amp.md) 的 **RL 风格奖励** 互补而非替代。同段姊妹 [MotionBricks #05](../methods/motionbricks.md) 更靠近 **实时机器人 WBC API**，Kimodo 偏 **离线高质量扩散 + 导演式编辑**。

## 核心原理

### 运动表示

- **平滑 root**：贴近动画工具中画路径的 root 表示，利于 2D 路点/稠密路径跟随且保持自然骨盆运动。
- **全局关节旋转与位置**：便于稀疏 **全身关键帧** 与 **末端约束** 直接覆写。
- **约束条件化**：约束与噪声运动 **同表示**；对受约束维度 **覆写** 并拼接 **constraint mask**，再与文本嵌入一并输入去噪器。

### 两阶段去噪器

1. **Root denoiser**：先预测全局 root 运动。
2. **Body denoiser**：将 root 结果变换为局部表示，再预测身体关节；最终输出为两阶段拼接的「干净」运动。

设计目标：分解 root/body 预测以 **减轻漂浮、脚滑** 等常见扩散运动伪影，同时保留灵活的多约束条件化。

### 流程总览

```mermaid
flowchart LR
  T[文本 prompt] --> E[条件编码]
  C[运动学约束<br/>关键帧 / 末端 / 2D 路径] --> M[约束覆写 + mask]
  N[噪声运动序列] --> M
  M --> R[Root 去噪器]
  R --> B[Body 去噪器]
  E --> R
  E --> B
  B --> O[干净骨架轨迹<br/>SOMA / G1 / SMPL-X]
  O --> P[ProtoMotions / MuJoCo]
  O --> S[GEAR-SONIC 跟踪]
  O --> G[GMR 等重定向<br/>SMPL-X 分支]
```

## 模型变体与选型

| 场景 | 推荐变体 |
|------|----------|
| 最强生成能力 / 生产向 | **Kimodo-SOMA-RP-v1.1**（Rigplay 700h） |
| 与 BONES-SEED 文献公平对比 | **Kimodo-SOMA-SEED-v1.1**（288h 公开数据） |
| Unitree G1 演示与 MuJoCo | **Kimodo-G1-RP-v1** |
| 重定向到其他机器人 | **Kimodo-SMPLX-RP-v1** → AMASS npz → GMR |

权重托管 Hugging Face，CLI/Demo 首次运行自动下载；详见 [sources/repos/kimodo.md](../../sources/repos/kimodo.md)。

## 工程要点（速览）

- **推理**：`kimodo_gen`；CFG 支持 `regular` / `separated`（文本 vs 约束分权重）；可选 `--no-postprocess` 关闭脚滑/约束后处理。
- **Demo**：`kimodo_demo` 时间线编辑多 prompt、多轨约束、多样本对比与导出。
- **显存**：全 GPU 约 **17GB**；`TEXT_ENCODER_DEVICE=cpu` 可换 <3GB VRAM。
- **导出**：NPZ 含 `smooth_root_pos`、`foot_contacts` 等；G1 → MuJoCo qpos CSV；SMPL-X → `*_amass.npz`。
- **本地 C++ 运行时**：无 Python / 低峰值显存推理见社区移植 [kimodo.cpp](./kimodo-cpp.md)（CPU/Vulkan GGUF；**不含**官方约束编辑与 77 关节展开）。同生态 [motion-bricks.cpp](./motion-bricks-cpp.md) Demo 可选 Kimodo 动画回放并接 GGML SONIC（GLB→`.mbstyle` 直转仍待集成）。

## 常见误区或局限

- **勿与 GEM/GENMO 混为一谈**：[GENMO](../methods/genmo.md) 侧重 **单目视频 → SMPL 估计/生成**；Kimodo 侧重 **文本 + 运动学约束 → 骨架轨迹合成**，二者在 NVIDIA 栈中互补（项目页将 GEM 列为相邻工作）。
- **与 ARDY 分工**：同 SIL 生态的 [ARDY](./ardy.md) 押 **自回归流式 + 交互实时**（SIGGRAPH 2026）；Kimodo 押 **离线 scaling + Benchmark + 多骨架变体**——需要导演式离线编辑选 Kimodo，需要游戏/仿真式在线路点与 prompt streaming 选 ARDY。
- **SEED 变体能力弱于 Rigplay 全量**：仅 288h 公开数据的 SEED 模型主要用于 **基准对比**，不等同于 RP 全量模型的上限。
- **运动学轨迹 ≠ 物理可行**：导入 ProtoMotions / SONIC 前仍需接触、平衡与跟踪策略；勿把生成 NPZ 直接当真机指令。

## 关联页面

- [AMP 运动先验专题](../overview/humanoid-amp-motion-prior-survey.md)（本文 #04/19）
- [Diffusion-based Motion Generation](../methods/diffusion-motion-generation.md) — 扩散式全身轨迹生成范式
- [MotionBricks](../methods/motionbricks.md) — 同生态实时潜空间生成式运动
- [GENMO / GEM](../methods/genmo.md) — 视频/多模态人体运动估计与生成
- [ProtoMotions](./protomotions.md) — 生成轨迹 → GPU 仿真 + RL
- [SONIC](./nvidia-sonic.md) — GEAR-SONIC 规模化运动跟踪
- [GR00T WholeBodyControl](./gr00t-wholebodycontrol.md) — SONIC 训练与推理代码仓
- [Unitree G1](./unitree-g1.md) — Kimodo-G1 目标平台
- [HY-Motion vs GENMO vs Kimodo](../comparisons/hy-motion-vs-genmo-vs-kimodo.md) — 三条「文本/多模态 → 人体运动」生成式骨干选型对比
- [ARDY](./ardy.md) — 交互式自回归扩散姊妹（实时流式文本 + 长时域约束）
- [GenTrack](./paper-gentrack.md) — 附录把 KIMODO-G1 当 robot-native 源对照；执行成功高、TMR 偏低
- [CoRe v0.1.0](paper-core.md) — 官方消费 Kimodo SOMA77 `.npz`，接触精炼到 11 台人形
- [Kimodo Qwen Adapter](./kimodo-qwen-adapter.md) — 社区 Qwen3-0.6B 文本编码器适配、4 位权重量化与 SOMA77→GLB 烘焙；常驻显存不等于峰值
- [kimodo.cpp](./kimodo-cpp.md) — LocalAI 的 C++/GGML 本地推理（SOMA/G1 GGUF；约束输入未移植）
- [motion-bricks.cpp](./motion-bricks-cpp.md) — MotionBricks C++/GGML 运行时；Demo 可接 Kimodo 动画 + SONIC

## 工程实践

[Kimodo 官方仓](https://github.com/nv-tlabs/kimodo)的 `kimodo_demo` 可启动文本和关键帧时间线，选择 SOMA / G1 / SMPL-X 骨架，再约束根路径、末端位置与全身姿态，采样生成运动。官方 README 说明全 GPU 推理显存约 **17 GB**；`TEXT_ENCODER_DEVICE=cpu` 能将显存需求降至 **3 GB 以下**，但更慢。Kimodo 产出的是运动学参考，真正驱动 G1 还须 retarget、物理跟踪与接触验证。未实际运行。

## 源码运行时序图

依据[官方 CLI 文档](https://research.nvidia.com/labs/sil/projects/kimodo/docs/user_guide/cli.html)与 README 的应用入口，描述可核对的应用调用边界，内部 Python 运行路径未逐函数追踪。

```mermaid
sequenceDiagram
 autonumber
 actor U as 用户
 participant A as kimodo_demo / CLI
 participant C as 约束输入
 participant M as Kimodo root / body 模型
 participant V as 时间线预览与导出
 U->>A: 选择 SOMA/G1/SMPL-X
 A->>C: 文本、路径及关节关键帧
 C->>M: 条件与 mask
 M-->>V: 生成运动学姿态序列
 V-->>U: 预览与导出
```

## 参考来源

- [sources/repos/kimodo.md](../../sources/repos/kimodo.md)
- [sources/repos/kimodo-cpp.md](../../sources/repos/kimodo-cpp.md) — LocalAI C++/GGML 移植与 GGUF 权重边界
- [sources/sites/kimodo-project.md](../../sources/sites/kimodo-project.md)
- [sources/papers/kimodo_arxiv_2603_15546.md](../../sources/papers/kimodo_arxiv_2603_15546.md)
- [humanoid_amp_survey_04_kimodo_scaling_controllable_human_motion_generat.md](../../sources/papers/humanoid_amp_survey_04_kimodo_scaling_controllable_human_motion_generat.md) — AMP 专题策展摘录
- [humanoid_amp_survey_19_catalog.md](../../sources/papers/humanoid_amp_survey_19_catalog.md) — AMP 专题总表
- [wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md) — 微信公众号编译导读

## 推荐继续阅读

- [机器人论文阅读笔记：Kimodo](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/14_Human_Motion/Kimodo__Scaling_Controllable_Human_Motion_Generation/Kimodo__Scaling_Controllable_Human_Motion_Generation.html)
- [Kimodo 技术报告 PDF](https://research.nvidia.com/labs/sil/projects/kimodo/assets/kimodo_tech_report.pdf)
- [Kimodo 官方文档](https://research.nvidia.com/labs/sil/projects/kimodo/docs)
- [arXiv:2603.15546](https://arxiv.org/abs/2603.15546) — *Kimodo: Scaling Controllable Human Motion Generation*
- [ProtoMotions × Kimodo 数据准备](https://protomotions.github.io/getting_started/kimodo_preparation.html)
- [kimodo.cpp](https://github.com/localai-org/kimodo.cpp) — LocalAI C++/GGML 本地推理移植

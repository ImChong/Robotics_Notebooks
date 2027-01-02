---
type: entity
project_id: robota-pd
arxiv: "2612.46308"
project: https://robota-ai.github.io/robota-pd/
tags: [paper, robot-use-agent, agentic-robotics, reinforcement-learning, privileged-distillation, nvidia]
status: complete
updated: 2027-01-02
authors: [Peiran Wu, Yunze Liu, Jing Wang, Haonan Ge, Yuchao Gu, Jin Cao, Yunong Liu, Zhuoyang Zhang, Wenkun He, Yecheng Wu, Dantong Niu, Zhen Dong, Yuke Zhu, Linxi Fan, Song Han, Han Cai]
institutions: [nvidia]
summary: "Robota-PD 以同初态的冻结特权教师与学生双分支纯 RL rollout，通过对象轨迹奖励与超教师优势提升实现 Fast 短推理和 Lite 高效训练。"
original: ../../sources/papers/robota_pd_arxiv_2612_46308.md
sources:
  - ../../sources/papers/robota_pd_arxiv_2612_46308.md
  - ../../sources/sites/robota-pd.md
  - ../../sources/repos/robota-pd.md
related:
  - ../methods/reinforcement-learning.md
  - ../methods/robot-agent-harness.md
  - ./paper-pear-robot-use-rl.md
  - ./paper-robota-rsi.md
  - ./paper-robota-embed.md
---

# Robota-PD：以特权蒸馏压缩机器人使用智能体的推理与训练开销

## 一句话定义

同一场景下让有额外训练期特权的冻结教师与普通学生独立互动，学生只用自己的强化学习轨迹，通过对照教师的对象运动和任务结果获得奖励/优势，而非模仿教师 token。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PD | Privileged Distillation | 教师特权仅进入奖励/优势 |
| RUA | Robot-Use Agent | 多轮观察、语言推理与工具执行 |
| RL | Reinforcement Learning | 仅学生 rollout 更新模型 |
| GRPO | Group Relative Policy Optimization | 组内相对回报归一化优势 |
| DAPO | Decoupled Clip and Dynamic sAmpling Policy Optimization | 使用动态过滤同回报组 |
| CoT | Chain of Thought | Fast 约束每轮思考长度 |
| GT | Ground Truth | Lite 教师 simulator 特权位置真值 |
| DTW | Dynamic Time Warping | 比较对象三维轨迹 |
| IK | Inverse Kinematics | Harness 检查与执行可达位姿 |
| MAE | Mean Absolute Error | 真实静态图像对定位误差 |

## 为什么重要

[PEAR](paper-pear-robot-use-rl.md) 证明仿真 RL 可以训练原生机器人使用，但长推理与大量 GPU-hours 妨碍部署和迭代。Robota-PD 设计两个不同问题：Fast 缩短现成模型推理；Lite 训练能准确调用可观测几何工具的新模型。相比 [Robota-RSI](paper-robota-rsi.md) 的固定权重 harness 自改进，PD 更新模型权重，和 [Robota-Embed](paper-robota-embed.md) 的经验检索也不是同一方法。

| 项目 | 内容 |
|---|---|
| 机构 | 英伟达（NVIDIA） |
| 论文 | [arXiv:2612.46308v1](https://arxiv.org/abs/2612.46308v1)，2026-12-29 |
| 模型 | Qwen3.8-27B（Fast 从 PEAR LIBERO-only step225 起步） |
| 项目状态 | [项目页](https://robota-ai.github.io/robota-pd/)，[家族仓库 PD 子目录](https://github.com/robota-ai/robota/tree/ad2f097fadf39ae9c083cf819ff02ea53b850b02/robota-pd) 尚无训练脚本/权重 |

## 核心原理与流程总览

1. 组内采样 8 学生 / 8 冻结教师，从同初态分别 rollout。教师不纳入学生回报均值、标准差或 loss；过滤零方差组。每步 token 平均 REINFORCE 更新，仅学生 token 有梯度，无 SFT、token/logit 匹配。
2. 教师至少成功一次而学生失败，额外奖励 (0.30 S_{traj})。运动对象路径采用 DTW、目标进展和夹爪接近，拒绝调用比例扣分。仅当教师全部完整失败且学生成功，优势改成 (1.35\max(A,0.25))；Boost 操作的是 advantage 而非 reward。双方都成功不额外触发轨迹奖励。
3. **Fast**：高 effort 教师和低 effort 学生同起点 PEAR，CoT 长度处罚死区 1024 token、上限 3072、成功 bonus 0.08（长度下限 256）。二值任务成功与处罚/奖励权重设计保证“失败但简短”不获更高回报。
4. **Lite**：阶段 1 分别训练教师（投影仿真真值替换输入）与 RGB-only 学生；阶段 2 冻结教师并启用轨迹奖励及 Boost。学生从两台标定 RGB 相机、状态、语言、交互历史，生成 JSON 工具调用及笛卡尔增量，经 IK 执行；locate 双射线三角化、measure 平面定向框、look 重投影、reach 检查 IK、note/finish。几何工具不调用外部视觉模型。训练期感知奖励衡量二维指点、深度和姿态，学生在训练及部署均不输入模拟器真值。

```mermaid
flowchart TD
  INIT["相同场景初态"] --> T["冻结特权教师 rollout"]
  INIT --> S["学生部署约束 rollout"]
  T --> CMP["比较任务结果与对象轨迹"]
  S --> CMP
  CMP --> R["任务 + Fast CoT 或 Lite 感知 + 条件轨迹奖励"]
  R --> N["仅学生组归一化 / 动态过滤"]
  CMP --> B["完整教师全失败且学生成功：优势 Boost"]
  N --> B
  B --> OPT["学生自身 token-mean RL 更新"]
  OPT --> S
  S --> DEP["部署：低 effort 或 RGB 多视角工具"]
```

## 源码运行时序图

**不适用**：官方家族仓库固定版本的 PD 子树为 README/展示资产，明示代码及训练脚本待发布，未见实际训练/部署入口与 PD 权重；图为论文机制，非可执行源码调用图。见[仓库核查](../../sources/repos/robota-pd.md)。

## 工程实践

- Fast 基于现成 PEAR、40 个更新步，约 0.2k 等效 H100 GPU-hours；不是从零到 46.3% 的成本。训练 64 H100，其中 16 trainer、48 rollout。
- Lite 教师 158 步约 0.6k H100 等效 GPU-h，学生独立 162 步约 2k；再双分支 219 步，累计约 4.7k（含教师），扩展 Long 后累计 6k+。用 32 H200 或 16 GB200 分阶段运行。
- 异步 veRL + vLLM，独立模拟器 rollout/训练，NCCL 同步，允许最多 4 版本滞后，top-32 log-prob score centering，3 个 draft token MTP 推测解码；每步一个梯度更新、无 KL/entropy bonus/importance clipping。
- 真机系统接入时把工具几何重投影误差、两视角像素置信、IK 及执行失败分开报告。Lite 感知奖励需模拟器场景真值，仅训练可用，部署不可假设真实 GT。标定与噪声是敏感项。

## 实验评测与对比

| 作者报告 | 基线 → Robota-PD |
|---|---|
| Fast LIBERO 4-suite（2000 episodes） | 低 effort PEAR 13.3% → 46.3%，每轮 923 → 367 思考 token（剩余39.76%，**减少60.24%**，2.51×） |
| Fast zero-shot RoboDojo（328 episodes） | 17.7% → 29.3%，每轮 1120 → 420 tokens（减少62.5%）；双臂仿真 |
| Lite 三套 LIBERO（1500 episodes） | PEAR 同数据官方 checkpoint 73.6% / 13k+，Lite 72.7% / 4.7k；同算力复现的 PEAR 33.9% |
| Lite 四套 LIBERO（2000 episodes） | PEAR 74.4% / 20k+，Lite 71.3% / 6k+ |
| Lite Plus / Pro | 62.2 / 62.1% → 61.3 / 61.7%（扰动 10029 / 7999 episodes） |
| BOP YCB-Video 真实 500 图像对 | parsed-only 3D MAE 3.30→2.85 cm，MaskBoth 85.8→86.1%；非真实操作成功率 |
| 文本 / 多模态基准 | Base 87.2 / 77.2%，PEAR 87.3 / 76.8%，Lite 89.0 / 77.0%（较 PEAR +1.7/+0.2pp，较 Base +1.8/−0.2pp） |

**2027-01-02 复核：** arXiv 仍为 v1（19页），官网与官方仓库主分支 `ad2f097f` 一致，官方 PD 训练脚本仍待发布。16位署名已填入元数据，两位共同一作 Peiran Wu / Yunze Liu，通讯 Han Cai。独立重算三/四套与通用能力的6项表格均值；不把约数 GPU-hours 当精确倍率、也不把 Fast 已有模型的增量推理压缩成本当从零训练费用。四套 Lite 较 PEAR 低3.1pp，三套低0.9pp。

Lite 的 PEAR 比较同时改变 harness、奖励、教师及训练策略，不能把成本收益全归因于一项技术；直接给 black-box PEAR 套新 harness，三套成功率由 81.4% 降至 21.3%。Plus 噪声 46.0% 低于 PEAR 60.0%，而初始位姿扰动 61.7% 高于 37.9%。

## 结论

**特权教师提供奖励形状而非监督动作标签，支持学生探索不同解法；不能把缩短 token 直接等同于端到端控制延迟改善。**

- 以同初态、完整教师组控制对照，不能把超时算教师失败后 Boost。
- 明确 reward、advantage 与 loss 的不同位置；设置分数界防止失败靠简短或感知分取胜。
- 采用工具接口须训练适配；不能只更换 harness 后比较模型能力。
- 对真实 3D 图像指标保留 parsed-only 条件，单独验证机器人实际操作与时延分布。
- 需要额外训练实际预算和公开实现才能复现，不能把 PEAR 开源实现称作 PD。

## 局限与风险

所有 RL 训练与控制评测均为模拟环境；真实图像定位非真机操作。四套、扰动成绩没有全面超过基线；噪声下退化更大。比较的教师/学生规模为 27B，训练涉及多卡 64 H100 或 16 GB200；家族仓库 Apache-2.0 已存在并不意味 PD 代码/权重已公开。官方项目页播放的 50/100/200 tok/s 是演示控制参数，不是实测速率。

## 关联页面

- [机器人 Agent Harness](../methods/robot-agent-harness.md)：工具协议与反馈边界。
- [强化学习](../methods/reinforcement-learning.md)：组内回报/优势。
- [PEAR](paper-pear-robot-use-rl.md)：原生 RUA 基线。
- [Robota-RSI](paper-robota-rsi.md) / [Robota-Embed](paper-robota-embed.md)：独立研究方向。
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [全文及附录归档](../../sources/papers/robota_pd_arxiv_2612_46308.md)
- [项目页归档](../../sources/sites/robota-pd.md)
- [源码开放核查](../../sources/repos/robota-pd.md)

## 推荐继续阅读

- [论文全文](https://arxiv.org/html/2612.46308v1)
- [官网交互 case](https://robota-ai.github.io/robota-pd/#case)

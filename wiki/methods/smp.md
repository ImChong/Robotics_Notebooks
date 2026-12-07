---
type: method
tags: [score-matching, diffusion, generative-prior, humanoid, unitree-g1, paper, amp, motion-prior, sfu, nvidia, sony, stanford]
status: complete
updated: 2026-12-07
venue: arXiv
related:
  - ../entities/paper-smp.md
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-02-motion-imitation.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../entities/mimickit.md
  - ../entities/smp-g1-mjlab.md
  - ../entities/protomotions.md
  - ../entities/paper-fmp-humanoid.md
  - ./amp-reward.md
  - ./ase.md
  - ../entities/unitree-g1.md
  - ../entities/mjlab.md
  - ../entities/amp-mjlab.md
  - ../entities/paper-cmp.md
  - ../entities/paper-pfm-hr.md
original:
  - ../../sources/papers/smp.md
sources:
  - ../../sources/papers/smp.md
  - ../../sources/sites/smp-project.md
  - ../../sources/repos/senlanke_mimic.md
  - ../../sources/repos/smp_suz_tsinghua.md
  - ../../sources/papers/humanoid_amp_survey_03_smp_reusable_score_matching_motion_priors_for_ph.md
  - ../../sources/papers/humanoid_amp_survey_19_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/pfm_hr_arxiv_2608_03227.md
summary: "SMP (Score-Matching Motion Priors) 通过预训练扩散模型作为“冻结奖励器”，用于可复用的运动风格奖励与生成式初始化；只有先验训练完成后的下游强化学习不再依赖原始动作库。"
---

# SMP：基于得分匹配的可复用运动先验 | Reusable Score-Matching Motion Priors

## 一句话定义

SMP 将预训练后冻结的运动扩散模型变成风格奖励和初态生成器。训练先验需要动作数据；下游策略训练无需再次读取原始动作库，部署时只运行策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SMP | Score-Matching Motion Prior | 可复用的 score-matching 运动先验模块 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| ADD | Adversarial Differential Discriminator | 差分判别、减少碎片化 reward 的 AMP 演进 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

同一个先验可以为若干任务评估动作风格，不必每换任务都重训判别器或指定一条参考轨迹。解耦的是先验训练和策略训练，并不是去掉任务奖励、动力学约束或数据依赖。

## Survey 坐标（策展索引）

### 在 AMP 运动先验专题 19 篇中

| 字段 | 内容 |
|------|------|
| 编号 | 03/19 |
| 分组 | 01 分布约束与先验组件化 |
| 索引来源 | [具身智能研究室 · AMP 运动先验专题长文](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w) |

## 核心原理与技术路线

### 1. 冻结的扩散模型作为奖励
与 AMP 不同，SMP 不需要判别器与策略共同训练。
- **预训练**：在动作数据集上预训练一个扩散模型。
- **冻结奖励**：在 RL 阶段，扩散模型被冻结，不再需要原始数据集。

### 2. 从 SDS 误差到标量奖励

SDS（Score Distillation Sampling）的去噪误差是代理量，不是最终奖励。冻结网络在加噪后的策略运动窗口上预测噪声；用预测噪声与实际噪声的平方差作为误差。SMP 对误差作负指数映射，使风格奖励落在 0 到 1 之间，再与任务奖励组合。策略通过 PPO 更新，不对冻结先验反传。

### 3. ESM（Ensemble Score-Matching）与自适应归一化

使用同一个网络在一组固定噪声步上推理，而不是训练多个模型。论文默认选择 8、15、22；自适应归一化用各步误差的运行均值消除不同噪声步的尺度差，再聚合。论文表 5 中，后空翻的位置跟踪误差由单随机噪声步的 0.195 m 降至集合评估的 0.069 m，但跑步未改善。这是仿真消融，不是真机数据。

### 4. GSI (Generative State Initialization)
利用冻结 prior 采样 motion window 作为 reset 初态，并 priming 在线运动特征缓冲，使 SDS 奖励从第一步起有效；RL 阶段无需再访问原始 MoCap 轨迹库。

## 训练管线（概念）

```mermaid
flowchart TD
  A["MoCap / 动作 CSV"] --> B["窗口化 + 归一化"]
  B --> C["DDPM 预训练 ε-预测器"]
  C --> D["冻结 prior checkpoint"]
  D --> E["固定噪声步去噪误差 → 归一化 → 风格奖励"]
  D --> I["GSI 采样初态与预填运动窗口"]
  I --> E
  F["下游 task 奖励"] --> G["组合：加性 MimicKit<br/>或乘性 G1 复现"]
  E --> G
  G --> H["自然且完成任务的行为"]
```

## 源码运行时序图

入口命令：`uv run scripts/train.py Smp-Forward-G1 --env.scene.num-envs=4096`（先验可用 `uv run scripts/pretrain.py --data-dir datasets/npz/forward/ ...` 自训，也可直接用仓库内置 checkpoint）。

```mermaid
sequenceDiagram
    autonumber
    participant CSV as csv_to_npz.py
    participant Norm as compute_norm_stats.py
    participant Pre as pretrain.py
    participant Train as scripts/train.py
    participant Env as mjlab ManagerBasedRlEnv
    participant Evt as events.py init_smp_state 与 gsi_reset
    participant Rew as rewards.py task_smp_product
    participant Prior as 冻结 DiffusionDenoiser
    participant PPO as mjlab RSL-RL PPO

    CSV->>Norm: LAFAN G1 CSV 重放 FK 后切成 59 维窗口 NPZ
    Norm->>Pre: 全库 q01 与 q99 写入 norm_stats.npz
    Pre->>Prior: DDPM 加噪 + L1 预测噪声 保存 pretrained_*.pt
    Train->>Env: import smp.rl.tasks 注册 Smp-Forward-G1 并交给 mjlab train main
    Env->>Evt: startup 事件 load_denoiser 冻结先验并预采样 GSI 窗口池
    Evt->>Env: reset 事件 gsi_reset 写入末帧状态并预填 MotionFeatureBuffer
    loop 每个控制步
        PPO->>Env: 动作
        Env->>Rew: 回传仿真状态
        Rew->>Prior: 在固定步 8 15 22 加噪当前窗口并预测噪声
        Prior-->>Rew: 噪声误差 经 DiffNormalizer 归一化
        Rew-->>PPO: 奖励 = 任务项 x exp(-ws x 误差)
    end
    Evt-->>Env: 每 2400 步 gsi_refresh 用 DDPM 采样替换池内窗口
```

图依据：`SUZ-tsinghua/smp@28d1dfd`（2026-12-07 核对），通读了 `README.md`、`scripts/train.py`、`scripts/pretrain.py`、`scripts/csv_to_npz.py`、`scripts/compute_norm_stats.py`、`src/smp/rl/events.py`、`rewards.py`、`rl_cfg.py`、`utils.py` 及 `tasks/steering/forward_env_cfg.py`。PPO 本体来自 mjlab 依赖，未单独读其源码；未下载数据集、未运行训练。此为 mjlab 上的 G1 复现，论文作者的官方实现见 [MimicKit](../entities/mimickit.md)。

## 工程实践：G1 + mjlab 复现

[MimicKit](../entities/mimickit.md) 提供论文级 SMP **官方**参考实现，但 **未内置 Unitree G1**。[senlanke/mimic](https://github.com/senlanke/mimic)（归档于 [sources/repos/senlanke_mimic.md](../../sources/repos/senlanke_mimic.md)，枢纽页 [smp-g1-mjlab](../entities/smp-g1-mjlab.md)）与 [SUZ-tsinghua/smp](https://github.com/SUZ-tsinghua/smp) 在 [mjlab](../entities/mjlab.md) 上补齐 G1 特征维度（59-d/帧）、四套任务（Forward / Steering / Location / Getup）与三套 **预置 prior**；奖励采用 **乘性** `r = task × r_smp`，与论文和官方实现的加权相加口径不同；乘性也改变了低任务奖励时的风格奖励信号，不能直接横比。同仓 2026-08-29 起还挂 **CMoE-G1**（移植完成）与 **AME-G1\***（未验证），不要和 SMP 任务混用。论文实体页见 [paper-smp](../entities/paper-smp.md)。与 [AMP_mjlab](../entities/amp-mjlab.md) 对照时：前者是 **生成式冻结先验**，后者是 **对抗判别器 + 参考 clip**。

## 与其他工作对比

| 方法 | 风格信号 | 下游训练与部署的区别 |
|---|---|---|
| [AMP](./amp-reward.md) | 判别器分数 | 常见设定是判别器与策略共同训练 |
| SMP | 冻结扩散模型的去噪误差 | 不构造显式跟踪参考；部署不运行扩散模型 |
| [FMP](../entities/paper-fmp-humanoid.md) | 对当前运动窗做条件流投影，再跟踪显式参考 | 可检查具体动作偏差；与 SMP 同样只在训练时用先验 |

## 局限与风险

不同先验的训练分布、时间窗口和噪声调度会影响风格奖励。先核对动作重定向、特征顺序和历史窗口，再用相同任务奖励比较训练。论文中特定 HighKnees 任务的 600M 样本训练约 11.5 小时，AMP 约 6.2 小时；其先验模型大小不同，不能外推成固定倍率。真机部署不运行先验不等于所有仿真技能都做过真机验证。

## 结论

SMP 的复用单位是冻结的运动先验，不是已经训练好的控制策略。工程上应分开验证去噪奖励、初始化覆盖度和真实任务表现。

## 主要技术路线
| 阶段 | 关键技术 | 说明 |
|------|---------|------|
| **先验建模** | Diffusion / Score-based Model | 学习专家动作的概率密度梯度场 |
| **策略优化** | Score Distillation | 将生成模型的得分作为 RL 的外部奖励信号 |
| **初始化** | GSI (Generative State Initialization) | 利用生成模型代替传统 RSI 数据集采样 |

## 关联页面
- [SMP 论文实体页](../entities/paper-smp.md) — 摘要、结论、源码运行时序图与开源核查。
- [senlanke/mimic（SMP / CMoE / AME）](../entities/smp-g1-mjlab.md) — G1 mjlab 枢纽：SMP 完整、CMoE 移植、AME 未验证。
- [MimicKit](../entities/mimickit.md) — 原版 SMP / AMP / ADD 统一代码底座。
- [CMP 上下文感知运动先验](../entities/paper-cmp.md) — 用相关度软重权把 SMP（及 AMP）改成上下文条件适配。
- [protomotions](../entities/protomotions.md) — 提供大规模并行训练支持。
- [概率流形式化](../formalizations/probability-flow.md)
- [AMP](./amp-reward.md) — 传统的判别器路线；[AMP_mjlab](../entities/amp-mjlab.md) 为 G1 工程对照。
- [Unitree G1](../entities/unitree-g1.md) — 论文附录与 G1 复现的目标平台。
- [Diffusion Policy](./diffusion-policy.md) — 同样基于扩散模型，但 SMP 侧重于作为先验奖励。
- [PFM-HR](../entities/paper-pfm-hr.md) — 无序姿态 Flow Matching + PGS；相对 SMP 不依赖有序 clip，但也不建模时序方向（arXiv:2608.03227）。
- [Sim2Real](../concepts/sim2real.md) — SMP 提供的结构化先验增强了迁移鲁棒性。

## 参考来源
- [sources/papers/smp.md](../../sources/papers/smp.md)
- [sources/sites/smp-project.md](../../sources/sites/smp-project.md)
- [sources/repos/senlanke_mimic.md](../../sources/repos/senlanke_mimic.md)
- [sources/repos/smp_suz_tsinghua.md](../../sources/repos/smp_suz_tsinghua.md)
- [Mu 等：SMP 论文 v3，§5、§9–11 与附录 F–G](https://arxiv.org/html/2512.03028v3)。
- [CMP（arXiv:2608.03234）](../../sources/papers/cmp_arxiv_2608_03234.md) — 上下文条件适配扩展到 SMP。
- 原始抓取：[wechat_humanoid_amp_19_survey_2026-05-26.md](../../sources/raw/wechat_humanoid_amp_19_survey_2026-05-26.md)


## 推荐继续阅读

- [SMP 论文实体页](../entities/paper-smp.md)：原文实验和官方训练源码时序。
- [G1 mjlab 复现](../entities/smp-g1-mjlab.md)：核对机器人特征和奖励组合。
- [FMP](../entities/paper-fmp-humanoid.md)：比较标量风格奖励与显式动作参考。

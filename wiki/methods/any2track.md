---
type: method
tags: [rl, adaptation, world-model, transformer, locomotion]
status: complete
updated: 2026-12-10
summary: "Any2Track 与 RGMT 代表了基于 Transformer 和世界模型的自适应运动控制范式，通过显式建模历史扰动与未来指令来实现鲁棒的轨迹跟踪。"
original: ../../sources/papers/extreme_rgmt_arxiv_2607_20110.md
sources:
  - ../../sources/papers/motion_control_projects.md
  - ../../sources/papers/motion_cerebellum_64_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md
  - ../../sources/papers/extreme_rgmt_arxiv_2607_20110.md
related:
  - ../overview/humanoid-motion-cerebellum-technology-map.md
  - ../overview/motion-cerebellum-category-04-wbt-base.md
  - ./model-based-rl.md
  - ./beyondmimic.md
  - ../concepts/domain-randomization.md
  - ../entities/paper-extreme-rgmt.md
  - ../entities/paper-hrl-stack-14-robust-and-generalized-humanoid-moti.md
---

# Any2Track & RGMT: 增强型自适应与时序建模

在复杂的人形机器人控制任务（如多步动作模仿或动态越障）中，传统的单帧马尔可夫决策过程 (MDP) 往往不足以捕捉环境的非平稳性（如地面滑移、外力扰动）。**Any2Track** 与 **RGMT** 代表了通过引入 Transformer 和世界模型来增强策略自适应能力的先进技术路线。

## 一句话定义

**Any2Track & RGMT: 增强型自适应与时序建模**：Any2Track 与 RGMT 代表了基于 Transformer 和世界模型的自适应运动控制范式，通过显式建模历史扰动与未来指令来实现鲁棒的轨迹跟踪。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MDP | Markov Decision Process | 状态–动作–奖励–转移的标准序贯决策建模框架 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| RGMT | Robust and Generalized Humanoid Motion Tracking | 动力学条件聚合参考命令的通用全身跟踪器 |
| Extreme-RGMT | Extreme Robust and Generalized Motion Tracking | RGMT 的两阶段高动态持续学习扩展 |

## 为什么重要

- **研究与工程定位：** Any2Track 与 RGMT 代表了基于 Transformer 和世界模型的自适应运动控制范式，通过显式建模历史扰动与未来指令来实现鲁棒的轨迹跟踪。
- **知识网络作用：** 补充同类方法、系统边界与选型证据，支撑下游控制器或系统集成设计。

## 核心机制

Any2Track 与 RGMT 代表了基于 Transformer 和世界模型的自适应运动控制范式，通过显式建模历史扰动与未来指令来实现鲁棒的轨迹跟踪。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

- 在工程复现与系统集成中需明确实时预算、硬件接口/仿真环境版本与安全保护阈值，并按目标平台标定关键超参。

## RGMT: 基于 Transformer 的 Actor 网络

**RGMT** (Real-to-Game Motion Tracking) 强调了对历史信息和未来指令的重新编码。

### 1. 核心架构
- **历史编码器 (History Encoder)**：使用**因果 Transformer (Causal Transformer)** 处理最近 $K$ 步的本体感知数据。
    - **位置编码**：加入正弦位置编码以保留时间顺序。
    - **自注意力**：提取运动趋势和接触状态特征。
    - **池化**：通过最大池化得到固定长度的“动态特征向量”。
- **指令编码器 (Instruction Encoder)**：
    - **交叉注意力 (Cross-Attention)**：以动态特征向量作为查询 (Query)，从未来的指令窗口（参考关节位置等）中有选择地聚合信息。
    - **作用**：根据机器人当前的物理状态，自动筛选出最相关、最可行的指令片段。

### 2. 动作输出 (Action Output)
不同于传统的绝对角度预测，RGMT 预测**残差关节位置指令**：
$$
q_{target} = q_{ref} + \text{actor}(\text{obs}, \text{instruction\_feat})
$$

## Any2Track: 世界模型驱动的两阶段自适应

**Any2Track** 进一步将“识别扰动”与“调整动作”在架构上进行了解耦。

### 1. 两阶段训练流程
1. **第一阶段：基础技能学习**
   - 在理想/标准环境下训练一个基础动作策略。
2. **第二阶段：适配器与世界模型训练**
   - **冻结**基础动作策略。
   - **历史编码器**：观察长时序历史，输出扰动特征（Latent Representation）。
   - **世界模型 (World Model)**：辅助任务。利用扰动特征预测未来 $N$ 步的状态。预测越准，说明扰动特征提取越有效。
   - **适配器 (Adapter)**：根据扰动特征调整基础策略的输出。

### 2. 部署优势
在实际部署时，**世界模型被丢弃**，仅保留轻量级的历史编码器和适配器。这种架构使得机器人能够在不改变核心技能逻辑的情况下，通过“外挂”适配层快速适应滑移地面或负载变化。

## 主要技术路线

```mermaid
flowchart LR
  H["长时序本体历史"] --> HE["历史编码器 (Causal Transformer)"]
  HE -->|"阶段 2 训练期"| WM["辅助世界模型<br/>(预测未来 N 步，部署时丢弃)"]
  HE -->|"扰动隐特征"| AD["残差适配器 (Adapter)<br/>alpha * tanh(action)"]
  R["冻结基础策略 / 参考 q_ref"] --> SUM["q_target = q_ref + residual"]
  AD --> SUM
```

| 模块 | 关键技术 | 优势 |
|------|---------|------|
| **时序特征提取** | 历史编码器 (History Encoder) | 从长历史序列中识别隐式物理参数与扰动 |
| **自适应机制** | 世界模型 (World Model) 辅助训练 | 通过预测任务强制模型理解环境交互规律 |
| **策略调节** | 冻结基座 + 残差适配器 (Adapter) | 保持核心技能不变的同时快速适应新工况 |
| **输入增强** | Transformer 交叉注意力 | 实现“当前状态”与“未来指令”的最优匹配 |

## 关键技术总结：Any2Track 的残差映射

Any2Track 采用了一种自适应缩放的残差映射方式，提高动作的准确性：
1. **Tanh 映射**：将策略输出映射到 $[-1, 1]$。
2. **关节自适应缩放**：引入超参数向量 $\alpha$，为髋、膝、踝等不同关节设置不同的活动范围缩放因子。
3. **指令偏移**：$q_{target} = q_{ref} + \alpha \cdot \tanh(\text{action})$。

## Extreme-RGMT：在 RGMT 上做高动态持续扩展

同作者线的 [Extreme-RGMT](../entities/paper-extreme-rgmt.md)（arXiv:2607.20110）保留动力学条件参考聚合，并加强分支出编码与 FSQ；Stage II 用 **PACE**（已掌握集 consolidation + 困难集 acquisition）与 **STAR**（高优势片段重采样）扩展空翻等技能，同时尽量保住 generalist 跟踪。选型时：要抗扰参考选择看 RGMT/Any2Track；要「同一策略覆盖高动态 + 脏在线 MoCap」看 Extreme-RGMT（截至 2026-07-23 **未开源**）。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [Model-Based RL](./model-based-rl.md) — 世界模型在 Any2Track 中的辅助作用。
- [BeyondMimic](./beyondmimic.md) — 同样强调参考轨迹跟踪。
- [Extreme-RGMT](../entities/paper-extreme-rgmt.md) — RGMT 后作：PACE + STAR 高动态扩展。
- [RGMT 论文实体](../entities/paper-hrl-stack-14-robust-and-generalized-humanoid-moti.md) — 42 篇栈策展页。
- [Switch](./switch-framework.md) — 引入了增强技能图与缓冲节点，彻底解决了 Any2Track 在处理大跨度动作切换时的失稳问题。
- [Domain Randomization](../concepts/domain-randomization.md) — 历史编码器本质上是在线识别被随机化的环境参数。

## 参考来源

- [sources/papers/motion_control_projects.md](../../sources/papers/motion_control_projects.md) — 飞书公开文档《开源运动控制项目》总结。
- [RGMT 项目主页](https://zeonsunlightyu.github.io/RGMT.github.io/)
- [Any2Track 项目主页](https://zzk273.github.io/Any2Track/)
- [Extreme-RGMT 论文归档](../../sources/papers/extreme_rgmt_arxiv_2607_20110.md)
- [motion_cerebellum_64_catalog](../../sources/papers/motion_cerebellum_64_catalog.md)
- [wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey](../../sources/blogs/wechat_embodied_ai_lab_humanoid_motion_cerebellum_survey.md)

## 继续阅读

- [humanoid-motion-cerebellum-technology-map](../overview/humanoid-motion-cerebellum-technology-map.md)
- [motion-cerebellum-category-04-wbt-base](../overview/motion-cerebellum-category-04-wbt-base.md)
- [model-based-rl](./model-based-rl.md)

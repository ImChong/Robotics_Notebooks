---
type: entity
tags: [paper, humanoid, rl, motion-control, multi-behavior, distillation, amp, teleai, unitree-g1, aaai]
status: complete
updated: 2027-01-02
arxiv: "2511.06371"
venue: AAAI 2026 Oral
summary: "AHC（AAAI 2026 Oral）三阶段：起身/行走专精策略（含 AMP）→ MoE 蒸馏统一 π^d → PCGrad 多任务微调得地形自适应 G1 控制器。"
related:
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/humanoid-amp-motion-prior-survey.md
  - ../methods/amp-reward.md
  - ../tasks/balance-recovery.md
  - ../tasks/locomotion.md
  - ./paper-unified-walk-run-recovery-sdamp.md
  - ./paper-amp-survey-12-haml.md
  - ./paper-host-humanoid-standingup.md
  - ../entities/unitree-g1.md
sources:
  - ../../sources/papers/adaptive_humanoid_control_ahc_arxiv_2511_06371.md
  - ../../sources/papers/humanoid_rl_stack_21_towards_adaptive_humanoid_control_via_multi_beha.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/papers/humanoid_amp_survey_11_towards_adaptive_humanoid_control_via_multi_beha.md
  - ../../sources/papers/humanoid_amp_survey_19_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md
original:
  - ../../sources/papers/adaptive_humanoid_control_ahc_arxiv_2511_06371.md
authors:
  - "Yingnan Zhao"
  - "Xinmiao Wang"
  - "Dewei Wang"
  - "Xinzhe Liu"
  - "Dan Lu"
  - "Qilong Han"
  - "Peng Liu"
  - "Chenjia Bai"
---

# AHC：多行为蒸馏与强化微调的自适应人形控制

**AHC**（*Towards Adaptive Humanoid Control via Multi-Behavior Distillation and Reinforced Fine-Tuning*，arXiv:2511.06371，**AAAI 2026 Oral**）在 [42 篇 RL 身体系统栈](https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA) 为 **21/42**（02 参考跟踪 · 通用控制），在 [AMP 专题](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w) 为 **11/19**（**03 多技能与自适应**）。核心：**先把走/起身专精策略（均含 AMP）压进统一身体，再强化微调适应地形**。

> 署名核对（2027-01-02）：[arXiv:2511.06371v3 作者元数据](https://arxiv.org/abs/2511.06371v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**两阶段管线：行为专精策略 π^b_r（起身）与 π^b_w（平地走）各含 AMP → DAgger + MoE 蒸馏为统一 π^d → 多任务 PPO 微调（双 critic + PCGrad + 地形课程）得地形自适应 π^AHC，在 G1 真机验证跌倒后续走与复杂地形。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AHC | Adaptive Humanoid Control | 多行为蒸馏与强化微调框架 |
| AMP | Adversarial Motion Prior | 各行为专精阶段的风格正则 |
| MoE | Mixture-of-Experts | 蒸馏阶段专家混合结构 |
| PCGrad | Projecting Conflicting Gradients | 多任务梯度冲突消解 |
| DAgger | Dataset Aggregation | 蒸馏模仿专家策略 |
| G1 | Unitree G1 Humanoid | 50 Hz 策略 / 500 Hz PD 真机平台 |

## 为什么重要

- **多行为必先「压进一个身体」：** 策展强调 AMP 是 **各专精阶段** 的风格项，而非事后给单技能打补丁；与 [SD-AMP #10](./paper-unified-walk-run-recovery-sdamp.md)（训练期门控单策略）、[HAML #12](./paper-amp-survey-12-haml.md)（条件 AMP teacher）并列多技能路线。
- **蒸馏不够、还需 RL 微调：** $\pi^d$ 在 hurdle/discrete 仅 **0.756 / 0.702** 成功率；$\pi^{\mathrm{AHC}}$ 达 **0.922 / 0.969**——说明 **地形自适应** 需第二阶段强化而非纯 BC。
- **PCGrad 实用价值：** walk / recovery **共享 actor、分行为 critic** 并行 PPO 时，PCGrad 缓解梯度冲突。
- **真机：** 跌倒起身续走、楼梯/坡地/障碍；相对 [HoST](./paper-host-humanoid-standingup.md) 关节加速度更平滑（AMP 引导自然起身）。

## 流程总览

```mermaid
flowchart TB
  subgraph s1 [Stage 1：行为专精]
    pr["π^b_r 起身<br/>多 critic + AMP"]
    pw["π^b_w 平地走<br/>AMP + LAFAN1"]
  end
  subgraph distill [蒸馏]
    moe["MoE π^d<br/>69 维本体"]
    dagger["DAgger<br/>S_r / S_w 监督"]
    pr --> dagger
    pw --> dagger
    dagger --> moe
  end
  subgraph s2 [Stage 2：强化微调]
    ft["π^ft ← π^d"]
    dual["walk + recovery 双任务 PPO"]
    pcg["PCGrad"]
    terr["地形：flat / slope / hurdle / discrete"]
    amp2["继续 AMP"]
    moe --> ft --> dual
    pcg --> dual
    terr --> dual
    amp2 --> dual
  end
  subgraph hw [G1 真机]
    piAHC["π^AHC"]
    dual --> piAHC
  end
```

## 核心机制（归纳）

### 1）Stage 1 — 行为专精

- **π^b_r：** 俯卧/仰卧起身；多 critic + AMP（起身 MoCap）；~10k iter。
- **π^b_w：** 速度跟踪平地走 + AMP（[LAFAN1](./lafan1-dataset.md)）；~10k iter。

### 2）蒸馏 — π^d

- **MoE** 结构；输入仅 **69 维本体**（无特权）。
- 按状态空间 $\mathcal{S}_r/\mathcal{S}_w$ 监督专家动作；~4k iter。
- 蒸馏后已能 **近跌倒恢复 + 更自然站立过渡**。

### 3）Stage 2 — 强化微调

- 初始化 $\pi^{ft}\leftarrow\pi^d$；walk / recovery **双 GPU** 并行 PPO。
- **共享 actor、分行为 critic**；**PCGrad**；地形课程 + **继续 AMP**。

## 结论

**AHC 的关键取舍是「先专精、再压进一个身体、最后用 RL 补地形」：蒸馏只负责统一多行为，真正让控制器能上复杂地形的是第二阶段的多任务强化微调。**

- 真正起作用的是 Stage 2 而非蒸馏本身：$\pi^d$ 在 hurdle/discrete 仅 **0.756 / 0.702**，加上双 critic + **PCGrad** + 地形课程后 $\pi^{\mathrm{AHC}}$ 达 **0.922 / 0.969**。
- **AMP 贯穿两阶段**：Stage 1 用起身 MoCap 与 LAFAN1 做风格正则，Stage 2 继续保留人形性——相对 [HoST](./paper-host-humanoid-standingup.md) 关节加速度更平滑正是这一先验的产物。
- 适用边界：专精策略 $\pi^b_w$ 在坡地成功率 **0.000**，单行为策略不具地形泛化；AHC 的收益也集中在「专精阶段已覆盖的行为 + 地形自适应」，新行为仍需回到 Stage 1。
- 蒸馏后策略只吃 **69 维本体**、无特权输入，这是它能直接落到 G1（50 Hz 策略 / 500 Hz PD）的前提；真机验证范围限于跌倒起身续走与楼梯/坡地/障碍。
- 与 [SD-AMP](./paper-unified-walk-run-recovery-sdamp.md) 对照：后者是训练期门控的**单策略端到端**，AHC 多出的「专精→蒸馏→微调」两段，换来的是坡地/障碍等**地形覆盖**。

## 源码运行时序图

**不适用：** 截至 2026-11-22 官方项目主页 [ahc-humanoid.github.io](https://ahc-humanoid.github.io) 仍标注 `Code (coming soon...)`，尚未发布可运行代码仓，故不绘制源码级时序图。

## 工程实践

| 训练阶段 / 配置 | 原文规格 |
|-----------------|----------|
| 仿真规模与控制频率 | Isaac Gym **4096** 并行环境；Unitree G1 **20 DoF**（不含腰部），**50 Hz** 策略 + **500 Hz** PD |
| Stage 1 专精策略 | $\pi^b_r$（俯/仰卧起身 + 多 critic + 起身 MoCap AMP）与 $\pi^b_w$（平地走 + LAFAN1 AMP）各 **10,000 iter** |
| DAgger 蒸馏 | MoE 结构仅输入 **69 维本体** $\bm{s}^{\mathrm{prop}}_t$，**4,000 iter**；按 $\mathcal{S}_r / \mathcal{S}_w$ 切换监督源 |
| Stage 2 双 GPU PCGrad 微调 | 在 **2×RTX 4090** 上各跑 walk / recovery 任务 **10,000 iter**，梯度回传主进程做 PCGrad 投影并广播更新共享 actor；保留分行为 critic 与 AMP；斜坡最高 `16.6°`、栅栏高 `0.1 m` |

## 常见误区或局限

1. **蒸馏一次即终点：** Table 1 显示 $\pi^d$ 在 hurdle/discrete **显著弱于** $\pi^{\mathrm{AHC}}$——第二阶段不可省。
2. **AMP 只在 Stage 1：** Stage 2 **继续 AMP** 保人形性；不是「微调时扔掉先验」。
3. **与 SD-AMP 重复：** SD-AMP **单策略端到端** 门控双判别器；AHC **专精→蒸馏→微调** 三阶段，覆盖 **坡地/障碍** 等地形自适应。
4. **独立走策略够强：** $\pi^b_w$ 在坡地成功率 **0.000**——专精策略 **不具地形泛化**，需 AHC 微调。
5. **纯本体盲走与行为数边界（§Future Work）：** 当前 69 维观测不含相机/雷达外感知，未来需接入外部感知并扩展至更多技能；且官方代码尚未开放。

## 实验与评测

| 设置 | AHC | π^d | π^b_w（坡地） |
|------|-----|-----|----------------|
| hurdle 成功率 | **0.922** | 0.756 | — |
| discrete 成功率 | **0.969** | 0.702 | — |
| 坡地 | 通过（**0.975**） | 0.160 | **0.000** |
| recovery discrete | **0.969** | 0.947 | HoST **0.843** |

- **PCGrad 与分行为 Critic 消融（Table 2）：** `AHC (ours)` 任务梯度余弦相似度 **0.535** vs 单共享 critic 无 PCGrad `0.247`，同时避免共享 critic 因奖励尺度差异忽略 locomotion。
- **真机：** 跌倒后起身续走（含斜坡与前后外力推搡）、复杂地形；关节加速度波动显著低于 HoST。

## 与其他工作对比

- [SD-AMP](./paper-unified-walk-run-recovery-sdamp.md)：训练期门控的单策略多行为控制；AHC 采用专精策略、MoE 蒸馏、再强化微调的阶段化路线，不能把两者视为同一训练方法。
- [HoST](./paper-host-humanoid-standingup.md)：侧重人形起身；AHC 进一步将起身恢复与持续行走、地形自适应联合训练。两者的对比应限定在论文实际报告的起身与恢复指标。
- [HAML](./paper-amp-survey-12-haml.md)：条件 AMP teacher 的多技能路线；AHC 的多行为融合核心是蒸馏后结合双 critic 与 PCGrad 微调。

## 关联页面

- 多技能姊妹：[SD-AMP #10](./paper-unified-walk-run-recovery-sdamp.md)、[HAML #12](./paper-amp-survey-12-haml.md)、[MoRE #08](./paper-amp-survey-08-more.md)
- 起身对照：[HoST](./paper-host-humanoid-standingup.md)
- 任务：[balance-recovery.md](../tasks/balance-recovery.md)、[locomotion.md](../tasks/locomotion.md)
- AMP 专题：[humanoid-amp-motion-prior-survey.md](../overview/humanoid-amp-motion-prior-survey.md)（#11/19）

## 参考来源

- [AHC（arXiv:2511.06371）](../../sources/papers/adaptive_humanoid_control_ahc_arxiv_2511_06371.md)
- [humanoid_rl_stack_21_towards_adaptive_humanoid_control_via_multi_beha.md](../../sources/papers/humanoid_rl_stack_21_towards_adaptive_humanoid_control_via_multi_beha.md)
- [humanoid_amp_survey_11_towards_adaptive_humanoid_control_via_multi_beha.md](../../sources/papers/humanoid_amp_survey_11_towards_adaptive_humanoid_control_via_multi_beha.md)
- [humanoid_amp_survey_19_catalog.md](../../sources/papers/humanoid_amp_survey_19_catalog.md)
- [wechat_embodied_ai_lab_humanoid_rl_motion_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md)
- [wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md](../../sources/blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md)

## 推荐继续阅读

- [机器人论文阅读笔记：Towards Adaptive Humanoid Control via Multi-Behavior Distillation and Reinforced Fine-Tuning](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Towards_Adaptive_Humanoid_Control_via_Multi-Behavior_Distillation_and_Reinforced_Fine-Tuning/Towards_Adaptive_Humanoid_Control_via_Multi-Behavior_Distillation_and_Reinforced_Fine-Tuning.html)
- [AHC 项目页](https://ahc-humanoid.github.io) — 视频与 BibTeX
- [arXiv:2511.06371](https://arxiv.org/abs/2511.06371) — AAAI 2026 Oral 正文
- [AMP 专题长文（微信公众号）](https://mp.weixin.qq.com/s/YZsm3855iP3TNTTt1aou7w)
- [SD-AMP 深读页](./paper-unified-walk-run-recovery-sdamp.md) — 另一路统一走跑起身

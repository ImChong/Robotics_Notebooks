---
type: concept
tags: [idm, inverse-dynamics-model, world-model, world-action-model, latent-action, video-policy]
status: complete
updated: 2026-12-09
summary: "逆动力学模型（IDM）从当前与未来观测或其特征推断动作；未来可来自真实轨迹或模型预测。它可以解码机器人动作，也可以学习不可直接执行的潜动作；勿与刚体逆动力学求力矩混淆。"
related:
  - ./world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/defi-decoupled-dynamics-vla.md
  - ../methods/mimic-video.md
  - ../methods/inverse-dynamics-control.md
  - ../overview/world-models-route-01-cascade.md
  - ../entities/paper-rcl-2302-00111-learning-universal-policies-via-text-guided-vide.md
  - ../entities/paper-shenlan-wm-02-vpp.md
  - ../entities/paper-shenlan-wm-03-lapa.md
  - ../entities/paper-ge-act-2.md
  - ../entities/paper-masked-visual-actions.md
  - ../queries/embodied-fm-taxonomy-loop.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2302_00111_learning-universal-policies-via-text-gui.md
  - ../../sources/papers/rcl_awesome_wam_2412_15109_predictive-inverse-dynamics-models-are-s.md
  - ../../sources/papers/shenlan_wm_survey_02_vpp.md
  - ../../sources/papers/shenlan_wm_survey_03_lapa.md
  - ../../sources/papers/mimic_video_arxiv_2512_15692.md
  - ../../sources/papers/defi_arxiv_2604_16391.md
  - ../../sources/papers/ge_act_2_arxiv_2609_05588.md
  - ../../sources/papers/masked_visual_actions_arxiv_2607_19343.md
original:
  - ../../sources/papers/defi_arxiv_2604_16391.md
  - ../../sources/papers/ge_act_2_arxiv_2609_05588.md
---

# 逆动力学模型（IDM，Inverse Dynamics Model）

**逆动力学模型（IDM）**：给定当前观测 $o_t$ 与未来观测（或其潜表示）$o_{t+k}$，预测把世界从前者带到后者的动作 $a_{t:t+k-1}$。在机器人学习里，它是「先预测未来、再反推动作」这条路线的动作解码接口：[世界模型 / 视频生成](../methods/generative-world-models.md) 负责回答「世界会怎么变」，IDM 只回答「这个变化对应什么动作」。

## 一句话定义

> **动作条件前向模型预测「这样做会发生什么」；IDM 推断「要从现在变到那样，可以怎么做」。** 指令条件的视频规划器也可给 IDM 提供未来观测，但它预测的是指令下可能的未来，不等于给定一个动作后预测结果。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IDM | Inverse Dynamics Model | 由当前 + 未来观测反推动作 |
| FDM | Forward Dynamics Model | 由当前观测 + 动作预测未来（世界模型的前向半边） |
| GIDM | General Inverse Dynamics Model | DeFI 里在无动作标签视频上自监督预训练的逆动力学模块 |
| WAM | World Action Model | 同时建模未来观测与动作的模型族 |
| IDC | Inverse Dynamics Control | 刚体逆动力学控制（求力矩），与 IDM 同名不同义 |

## 为什么重要

- **视频数据与动作数据可以分开用。** 无机器人动作标签的视频能训练预测器，也能用于自监督潜动作学习；要把结果译成某台机器人的控制指令，仍须验证动作接口及相应监督。省去视频侧动作标签不等于 IDM 只需少量示范（见 [级联架构路线](../overview/world-models-route-01-cascade.md)）。
- **它是世界动作模型分类的一条轴。** [World Action Models](./world-action-models.md) 把「接口」分成 **Joint prediction**（联合出观测与动作）与 **IDM**（先 $p(\mathbf{O}\mid h,\ell)$ 再 $p(\mathbf{A}\mid h,\mathbf{O})$）；读 WAM 论文时先认出动作是不是由 IDM 解出来的。
- **库内高频出现。** 数百个页面在 WAM、视频策略、潜动作语境里提到 IDM，本页是这些指称的统一落点。

## 核心原理

$$
\hat a_{t:t+k-1} = f_\theta\big(o_t,\ \hat o_{t+k}\big),\qquad \hat o_{t+k} \sim p_\phi(o_{t+k}\mid o_t, \ell)
$$

这是级联推理的简写。$p_\phi$ 是语言 $\ell$ 条件的视频 / 世界模型，$\hat o_{t+k}$ 可以是一帧、一个片段或视频骨干特征；$f_\theta$ 可额外读机器人状态，也可从条件动作分布采样。式子用离散步表示 $t$ 到 $t+k$ 的区间；工程中视频帧率、动作控制频率和每次实际执行的步数不一定相等。按「未来从哪来、IDM 怎么训」，库内实例大致分四种：

| 形态 | 未来表征 | IDM 训练信号 | 代表 |
|------|----------|--------------|------|
| 显式视频计划 + 独立 IDM | 生成的像素视频 | 机器人动作标签 | [UniPi](../entities/paper-rcl-2302-00111-learning-universal-policies-via-text-guided-vide.md) |
| 潜表示条件的 IDM 动作头 | 视频扩散中间特征 / 紧凑潜空间 | 机器人动作标签 | [VPP](../entities/paper-shenlan-wm-02-vpp.md)、[mimic-video](../methods/mimic-video.md)、[GE-Act 2.0](../entities/paper-ge-act-2.md) |
| 自监督潜动作 | 同轨迹的两个观测时刻 | 无动作标签学习潜动作；目标机器人监督另计 | [LAPA](../entities/paper-shenlan-wm-03-lapa.md)、[DeFI](../methods/defi-decoupled-dynamics-vla.md) 的 GIDM |
| 前向 / 逆向同一权重 | 掩码视频 | 同一视频模型 + 抽动作 IDM | [Masked Visual Actions](../entities/paper-masked-visual-actions.md) |

```mermaid
flowchart LR
  obs["当前观测 o_t"] --> fdm["视频 / 世界模型<br/>p(o_t+k | o_t, ℓ)"]
  lang["语言指令 ℓ"] --> fdm
  fdm --> fut["未来观测或潜表示"]
  obs --> idm["IDM<br/>p(a | o_t, o_t+k)"]
  fut --> idm
  idm --> act["动作块 a_t 到 a_t+k−1"]
  act --> exec["执行选定前缀"]
  exec --> next["读取新观测，进入下一轮"]
```

「IDM」不一定意味着推理时要先滚完整段视频：[World Action Models](./world-action-models.md) 指出部分 IDM 推理时不显式滚完整未来，[mimic-video](../methods/mimic-video.md) 就只取视频骨干的中间潜表示条件化流匹配动作解码器。[Seer](../entities/paper-rcl-2412-15109-predictive-inverse-dynamics-models-are-scalable.md)（Predictive Inverse Dynamics Models）在 RCL 象限里被归为 **One Model × IDM**，即预测与逆动力学放在同一模型内。

上图采用滚动执行；也可以一次执行完整动作块，代价是块内不根据新观测修正。

## 工程实践

- **先看逆向模块输出什么。** [DeFI 原文 §3.2–3.4](https://arxiv.org/html/2604.16391v1) 的 GIDM 预训练从同一视频的两时刻抽取潜动作；部署时使用预测的未来特征，再由下游训练的扩散适配器生成真动作。[GE-Act 2.0 原文 §3.4、§4](https://arxiv.org/html/2609.05588v3) 的 IDM 则以视觉潜变量和机器人状态为条件输出实际动作，独立预训练使用约 32,000 小时带动作标签的轨迹。两者不能都归成「只需少量动作标注」。
- **别让逆向模块成为短板。** [DeFI](../methods/defi-decoupled-dynamics-vla.md) 把前向（GFDM）与逆向（GIDM）分开在不同数据上预训练，并报告弱化逆向模块（如 VPP 式设计）会成为整条链路的瓶颈。
- **把预测、输出和执行的时长分开配置。** 较短的未来间隔可能不足以显露接触结果；较长的间隔会增加绕行、重抓等多条轨迹到达同一画面的可能性。比如模型可一次输出 16 步，但只执行前 4 步就重新观测；这个示例说明调度关系，不是推荐固定参数。
- **定位故障时先换掉预测未来做对照。** 在留出示范上，固定当前观测、机器人状态及解码器，分别输入同一轨迹的记录未来与预测未来（对纯潜表示模型，仅在两种输入可以投到同一特征接口时做）。记录未来也解不出动作，先查时间戳、坐标系、归一化和动作标签；仅预测组明显退化时，优先查预测内容与解码器条件分布的差异。最后在同一重规划频率下看闭环任务成功率，不用离线动作误差替代闭环结果。
- **命名先对齐。** 论文里的「inverse dynamics」若出现在控制 / 力矩语境，说的是 [逆动力学控制](../methods/inverse-dynamics-control.md)（$\tau = M(q)\ddot q + C\dot q + g$），不是本页的学习式 IDM。

## 局限与风险

- **一对多不可辨识：** 同样的视觉变化可由不同动作产生（遮挡、接触力、速度剖面不可见）；用平方误差做单点回归可能把互斥的动作模式平均。生成式动作头可以表达多种候选，但不能补回未观测到的物理信息。
- **预测像真，不代表动作配对正确。** 物理不可能的未来可能引出不可执行动作；即使未来本身可行，也可能与记录动作不一致。例如，同一物体从左右都能抓，预测走右边、监督却来自左边时，不能按逐步动作误差把右边判作错误。GE-Act 2.0 的 KASO 在训练时筛选与记录动作相容的预测未来，这不是部署时的安全校验。
- **潜动作 ≠ 真动作：** 自监督潜动作要再映射到机器人控制量，映射所需的标注量与本体差异决定了迁移上限。

## 关联页面

- [World Action Models](./world-action-models.md) — Joint prediction vs IDM 接口轴与文献实例
- [生成式世界模型](../methods/generative-world-models.md) — 视频 / 世界模型侧的前向预测
- [级联架构路线](../overview/world-models-route-01-cascade.md) — 先预测未来、再逆动力学解码的项目集合
- [DeFI](../methods/defi-decoupled-dynamics-vla.md) — 前向 / 逆向解耦预训练
- [mimic-video](../methods/mimic-video.md) — 视频潜表示条件的 IDM 式动作解码器
- [逆动力学控制](../methods/inverse-dynamics-control.md) — 同名不同义：刚体动力学求力矩
- [具身大模型分类学选型闭环](../queries/embodied-fm-taxonomy-loop.md) — World-Model 家族在选型闭环中的位置
- [ForceWAM](../entities/paper-forcewam.md) — 用任务 + 无任务 play 数据训练 IDM 学「动作如何改变接触」，把世界模型预测的视频 + 力矩未来转成动作

## 参考来源

- [UniPi（arXiv:2302.00111）](../../sources/papers/rcl_awesome_wam_2302_00111_learning-universal-policies-via-text-gui.md)
- [Predictive Inverse Dynamics Models / Seer（arXiv:2412.15109）](../../sources/papers/rcl_awesome_wam_2412_15109_predictive-inverse-dynamics-models-are-s.md)
- [VPP（arXiv:2412.14803）](../../sources/papers/shenlan_wm_survey_02_vpp.md)
- [LAPA（arXiv:2410.11758）](../../sources/papers/shenlan_wm_survey_03_lapa.md)
- [mimic-video（arXiv:2512.15692）](../../sources/papers/mimic_video_arxiv_2512_15692.md)
- [DeFI（arXiv:2604.16391）](../../sources/papers/defi_arxiv_2604_16391.md)
- [GE-Act 2.0（arXiv:2609.05588）](../../sources/papers/ge_act_2_arxiv_2609_05588.md)
- [Masked Visual Actions（arXiv:2607.19343）](../../sources/papers/masked_visual_actions_arxiv_2607_19343.md)

## 推荐继续阅读

- [UniPi: Learning Universal Policies via Text-Guided Video Generation](https://arxiv.org/abs/2302.00111)
- [Predictive Inverse Dynamics Models are Scalable Learners for Robotic Manipulation](https://arxiv.org/abs/2412.15109)
- [LAPA: Latent Action Pretraining from Videos](https://arxiv.org/abs/2410.11758)

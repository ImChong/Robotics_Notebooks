---
type: concept
tags: [latent-action, lam, inverse-dynamics, video-pretraining, vla, robot-learning]
status: complete
updated: 2026-12-09
summary: "潜在动作（隐式动作）是对一段状态变化中干预的压缩表示，可以从未标注机器人动作的视频推断；部署还要对齐目标机器人的真实动作接口。"
related:
  - ./inverse-dynamics-model.md
  - ./world-action-models.md
  - ../methods/behavior-cloning.md
  - ../methods/vla.md
  - ../entities/paper-shenlan-wm-03-lapa.md
  - ../entities/paper-rcl-2505-06111-univla-learning-to-act-anywhere-with-task-centri.md
  - ../entities/paper-rcl-2505-04999-clam-continuous-latent-action-models-for-robot-l.md
  - ../entities/paper-latent-actions-matter.md
original:
  - ../../sources/papers/rcl_awesome_wam_2505_06111_univla-learning-to-act-anywhere-with-tas.md
  - ../../sources/papers/rcl_awesome_wam_2505_04999_clam-continuous-latent-action-models-for.md
  - ../../sources/papers/latent_actions_matter_arxiv_2608_19613.md
sources:
  - ../../sources/papers/shenlan_wm_survey_03_lapa.md
  - ../../sources/papers/rcl_awesome_wam_2505_06111_univla-learning-to-act-anywhere-with-tas.md
  - ../../sources/papers/rcl_awesome_wam_2505_04999_clam-continuous-latent-action-models-for.md
  - ../../sources/papers/latent_actions_matter_arxiv_2608_19613.md
---

# 潜在动作模型（Latent Action Model，隐式动作模型）

## 一句话定义

**潜在动作模型（LAM）**把驱动一段观测变化的过程表示为低维向量或离散 token。这里的「隐式」是说表示没有预先规定成关节角、力矩或末端增量，不是说模型不输出表示，或者这个表示已经能控制机器人。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LAM | Latent Action Model | 学习表征观测转移的潜在动作模型 |
| IDM | Inverse Dynamics Model | 从观测对推断潜动作或控制指令 |
| VQ-VAE | Vector-Quantized Variational Autoencoder | 用有限码本把连续编码量化为离散表示 |
| VLA | Vision-Language-Action | 用视觉和语言条件预测动作的策略 |
| BC | Behavior Cloning | 在示范或代理标签上监督学习策略 |

## 为什么重要

真动作数据需要同步相机、状态与控制指令；公开视频通常只有观测。潜动作把「两个时刻之间发生了什么」转成预训练标签，或用于给无标签示范重标记。**省掉的是部分阶段的机器人动作标签，不是整个部署链上的监督。** 它与普通图像潜变量也不同：目标是解释转移，不只是压缩单帧外观。

## 核心机制：标注器、策略、执行接口

一种常见做法是从当前与未来观测提取潜动作，再用当前观测和潜动作预测未来图像或特征，用信息瓶颈限制对未来观测的直接复制。预训练策略只读当前观测与任务条件去预测代理标签，不能在部署时偷看真实未来。最后用带动作标签的机器人轨迹训练解码器，或直接替换动作头并微调，不一定保留显式的潜动作预测模块。

```mermaid
flowchart TD
  pair["训练：同一轨迹的当前与未来观测"] --> inv["逆向标注器：提取潜动作"]
  inv --> code["离散 token 或连续向量"]
  code --> recon["训练：结合当前观测预测未来特征"]
  code --> policy["预训练策略：由当前观测与任务预测代理标签"]
  policy --> align["带动作轨迹：训练动作解码器或替换动作头"]
  align --> run["部署：当前观测与任务变为目标机器人指令"]
  run --> next["执行后读取新的观测"]
```

| 一手实例 | 怎样学习潜动作 | 部署时怎样得到真动作 |
|----------|----------------|------------------------|
| [LAPA](../entities/paper-shenlan-wm-03-lapa.md) | 用帧对和 VQ-VAE 目标学习离散 token，再用视频和任务描述预训练 VLA | 微调时丢弃潜动作预测头，换成由末端增量标签监督的动作头；部署不先生成像素未来 |
| [UniVLA](../entities/paper-rcl-2505-06111-univla-learning-to-act-anywhere-with-task-centri.md) | 从语言条件下的观测转移提取任务相关的离散 token | 解码器用预测的潜动作与视觉条件产生动作块；真机设置还用到本体状态 |
| [CLAM](../entities/paper-rcl-2505-04999-clam-continuous-latent-action-models-for-robot-l.md) | 学连续潜动作，用少量配对真动作的 play 轨迹约束解码，再给无动作标签专家视频重标记 | 执行潜空间策略和动作解码器；证据限定所测同具身设置，不代表任意跨本体复用 |

## 工程实践：怎样验证表示真的有用

- **先定转移窗口。** 固定视频采样与动作时间戳；改变帧间隔会改变潜动作描述的是瞬间位移、接触起止还是一段技能。一个 token 不等同于一个控制周期。
- **用对照而不是只看重建。** 固定真动作标注量与闭环评测协议，比较有、无潜动作预训练，并分开测试相机移动、无关物体移动和目标交互。重建更好不是控制改善；分别报告留出动作误差与闭环任务成功率。
- **不要仅凭离散/连续判断强弱。** [What Matters for Latent Actions](../entities/paper-latent-actions-matter.md) 在统一框架比较潜动作建模和集成选择。比较时同时控制编码器、监督与策略适配；代理指标的赢家不宜当成跨数据集结论。
- **核对真动作接口。** 逐项检查坐标系、单位、频率、夹爪语义与限幅；相同视觉结果可由不同关节轨迹实现，不能直接凭潜动作码还原力矩。

## 局限与常见误区

- **潜动作不是任意变化的因果标签。** 相机运动、遮挡或干扰物也能引起跨帧变化；重建目标不能保证学到的是机器人可施加的干预。
- **潜动作是表示，IDM 是推断方向。** 逆向估计器可输出潜动作或真动作；有潜动作预训练的 VLA 不一定采用「先预测像素未来再逆推」的 WAM 架构。
- **跨本体共享不等于零样本控制。** 人和机器人可以共用任务变化的表示，但自由度、可达性与动作频率不同，仍须核对目标本体监督与实机边界。

## 关联页面

- [MiDiVLA](../entities/paper-midivla.md)：用视频训练多尺度量化器，选最粗层的九个 token 监督 VLA 预训练。

- [逆动力学模型（IDM）](./inverse-dynamics-model.md)：由观测变化反推潜动作或可执行动作。
- [世界动作模型（WAM）](./world-action-models.md)：潜动作可作为前向预测条件，但并非所有 WAM 都用它。
- [行为克隆](../methods/behavior-cloning.md)：区分代理标签模仿与真动作模仿。
- [视觉–语言–动作模型（VLA）](../methods/vla.md)：潜动作可用于预训练，部署动作接口仍需落地。
- [具身大模型分类学选型闭环](../queries/embodied-fm-taxonomy-loop.md)：在 VLA 与世界动作模型谱系中定位潜动作预训练接口。

## 参考来源

- [LAPA v2 §3、§6 与附录 A](https://arxiv.org/html/2410.11758v2)，及[既有文献归档](../../sources/papers/shenlan_wm_survey_03_lapa.md)。
- [UniVLA v3 原文](https://arxiv.org/abs/2505.06111v3)，及[原文核对归档](../../sources/papers/rcl_awesome_wam_2505_06111_univla-learning-to-act-anywhere-with-tas.md)。
- [CLAM v2 原文](https://arxiv.org/abs/2505.04999v2)，及[原文核对归档](../../sources/papers/rcl_awesome_wam_2505_04999_clam-continuous-latent-action-models-for.md)。
- [What Matters for Latent Actions in Robot Learning 原文](https://arxiv.org/abs/2608.19613)，及[原文核对归档](../../sources/papers/latent_actions_matter_arxiv_2608_19613.md)。

## 推荐继续阅读

- 对照 [LAPA §3.2–3.3](https://arxiv.org/html/2410.11758v2)：什么时候用离散 token 做监督，什么时候换掉该预测头。
- 阅读 [CLAM 原文](https://arxiv.org/abs/2505.04999v2)：连续潜动作的联合解码为何要用小批配对动作，结果在哪些设定得到验证。

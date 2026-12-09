---
type: concept
tags: [imitation-learning, covariate-shift, behavior-cloning, dagger, closed-loop]
status: complete
updated: 2026-12-09
summary: "闭环协变量偏移是策略的动作改变下一时刻输入，使部署访问的状态分布偏离专家示范；可通过受控闭环评测和恢复数据识别、缓解。"
related:
  - ../methods/behavior-cloning.md
  - ../methods/dagger.md
  - ../methods/imitation-learning.md
  - ../entities/paper-ross-dagger.md
original:
  - ../../sources/papers/dagger_reading_arxiv_1011_0686.md
sources:
  - ../../sources/papers/dagger_reading_arxiv_1011_0686.md
---

# 闭环协变量偏移（Covariate Shift in Closed-Loop Imitation Learning）

## 一句话定义

闭环协变量偏移（工程上也简称闭环偏移）指策略在部署时接收的是**自己先前动作造成的观测**，而训练时大多看到专家动作造成的观测；即便机器人、相机和环境不变，两者访问的状态分布仍可能不同。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| BC | Behavior Cloning | 在专家示范上监督学习观测到动作的映射 |
| IL | Imitation Learning | 用专家行为或轨迹学习策略 |
| DAgger | Dataset Aggregation | 聚合学习策略访问状态上的专家动作标注 |
| MDP | Markov Decision Process | 用状态、动作和转移建模序贯决策 |
| OOD | Out of Distribution | 分布外，不特指由策略自身造成的偏移 |

## 为什么重要

- **留出示范损失与闭环成功率回答不同的问题。** 在示范轨迹上预测下一步，下一帧由专家动作产生；部署时下一帧却由策略自己的动作产生。模型在测试集上的小误差可能在实际执行中把它带出数据覆盖范围。
- **偏移与误差累积不是同义词。** 偏移描述输入分布变化；累积描述误差造成的长期后果。能及时回到熟悉区域的策略可以经历偏移而不失败。
- **别与外源域偏移混在一起。** 光照、相机标定或初始布局改变，可以在执行第一步前就产生偏移；闭环偏移可以只由动作选错或历史动作反馈触发。二者部署时也可能同时发生。

## 核心原理

对于同一初始分布和相同环境，专家与学习策略分别诱导有限时域的平均状态分布：

$$
d_\pi(B)=\frac{1}{T}\sum_{t=1}^{T}\Pr_\pi(s_t\in B),
$$

其中 $B$ 是任一状态集合。行为克隆在专家分布 $d_{\pi^*}$ 上最小化动作损失，部署却在自身分布 $d_\pi$ 上执行。这里的 $d_\pi$ 描述环境状态，不直接等于策略收到的图像或历史输入分布：状态变化可经传感器映射影响观测，已执行的动作也可直接进入下一次输入。用成功运行的轨迹作为唯一训练数据时，即使后续失败状态里**正确动作仍定义良好**，模型也未必学过它。

```mermaid
flowchart LR
  demo["专家轨迹<br/>提供正常状态与动作标签"] --> bc["训练行为克隆"]
  bc --> obs["读当前观测"]
  obs --> act["策略生成并执行动作"]
  act --> env["环境改变状态<br/>历史动作也可能成为输入"]
  env --> obs
  env --> miss["偏离示范覆盖<br/>进入欠覆盖的恢复状态"]
  miss --> label["受控采样并请专家补标"]
  label --> bc
```

[DAgger 原论文](../../sources/papers/dagger_reading_arxiv_1011_0686.md) §2.1 给出有限时域、单步代价有界时的最坏情况：专家分布上的平均分类错误率为 $\epsilon$，额外总代价可达 $O(T^2\epsilon)$。它不是每条真机轨迹都会二次恶化的经验规律。若额外损失可由单次偏离、随后交回专家所增加的代价上界 $u$ 控制，且策略在其访问状态上的不匹配率为 $\epsilon$，相应界为 $uT\epsilon$；只有 $u$ 不随 $T$ 增长时，才可据此说对时域呈线性。

## 工程实践

1. **拆开两组实验。** 固定任务、环境与初始条件，先保留专家观测及动作历史做离线比较，再让策略在仿真或受控工作台用自己的执行历史闭环运行。分别记录离线动作损失、闭环成功率、首次偏离的时间、超出示范覆盖的时步比例、恢复成功率和干预次数。可用留出专家轨迹的状态或特征距离校准偏离阈值，且两组采用同一阈值与统计口径。对外源偏移另设相机、物体位置或负载的对照，不把它们和闭环因素一起改。
2. **针对欠覆盖状态补数据。** 例如插销第一次接触未对准时，不仅重录一条顺畅插入，还要从偏移位姿收集可验证的退出、重对准和恢复。方向和动作标签以当前状态为准，不截取一段正常示范硬贴过去。
3. **按反馈条件选办法。** 能在线获得可靠专家动作，可用 [DAgger](../methods/dagger.md) 式聚合；仅有固定数据和可信仿真时，可查支持集重叠、测试恢复覆盖，再考虑重加权等方法。明确缺少专家覆盖的状态不能靠给已有样本加权凭空学出动作。
4. **真机检查先约束风险。** 从仿真、低速、限位和可安全复位的小范围开始，定义接管、停机及接触力阈值；单报最后完成率会掩盖人工救回。无安全恢复路径的状态，不应为采集而故意触发。

## 局限与风险

- 新状态不是唯一故障来源。动作坐标系、延迟或控制频率不一致也会拉低闭环表现，先排除接口错误再归因。
- 能纠正统计偏移不等于能恢复物理任务：专家不可访问、传感器看不到关键状态、物体已不可逆落下时，补标或重加权都不保证恢复。
- [Spencer 等的原论文](https://arxiv.org/abs/2102.02872v2) 把情况拆成专家可被策略类表示、不可精确表示但访问分布比有界、不可精确表示且专家没有覆盖的困难情形。它说明行为克隆并非总会失效，固定示范加仿真也不是困难情形的通解；分布比估计、动力学可信度和可恢复性都是前提。

## 关联页面

- [行为克隆](../methods/behavior-cloning.md)：训练分布来自哪里、如何搭建监督基线。
- [DAgger](../methods/dagger.md)：如何聚合学习策略访问状态上的专家标注。
- [模仿学习](../methods/imitation-learning.md)：行为克隆、交互模仿与其他策略学习路线。
- [Ross 等 DAgger 论文节点](../entities/paper-ross-dagger.md)：算法、理论与实验的独立详情。
- [模仿学习纵深 Stage 1](../../roadmap/depth-imitation-learning.md#stage-1-模仿学习核心概念)：先分清离线指标与闭环指标，再对比 BC 和 DAgger。

## 推荐继续阅读

- [Ross, Gordon & Bagnell, AISTATS 2011](https://proceedings.mlr.press/v15/ross11a.html)：有限视域误差界与数据聚合，重点看 §2–4。
- [Spencer et al., Feedback in Imitation Learning](https://arxiv.org/abs/2102.02872v2)：三类偏移、固定示范与仿真反馈；[作者 PDF](https://jspencer.org/data/spencer2021feedback.pdf) 的 §4–5 和附录 A.5 分别解释支持集与可恢复性。

## 参考来源

- [DAgger 原文通读与定理、实验复核档案](../../sources/papers/dagger_reading_arxiv_1011_0686.md)

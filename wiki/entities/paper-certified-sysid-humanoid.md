---
type: entity
title: Certified Exciting Trajectories for Humanoid SysId
project_id: certified-sysid-humanoid
arxiv: "2612.33252"
project: https://gepetto.github.io/robot-motion/certified-sysid/
tags: [paper, humanoid, system-identification, dynamics, sim2real, motion-tracking, h1]
status: complete
updated: 2026-12-26
summary: "在 Unitree H1-2 上用归一化Fisher方差和VIF双阈值设计可复核的固定底座激励轨迹，结合实际力矩增益与摩擦辨识；独立真机60次动作模仿验证辨识模型降低基座、力矩/机械功误差，官方代码和模型仍待发布。"
original: ../../sources/papers/certified_sysid_arxiv_2612_33252.md
sources:
  - ../../sources/papers/certified_sysid_arxiv_2612_33252.md
  - ../../sources/sites/certified-sysid.md
related:
  - ../concepts/system-identification.md
  - ../methods/sim2real-joint-sysid-experiment-design.md
  - ../methods/joint-actuator-parameter-identification.md
  - ../methods/whole-body-motion-tracking.md
  - ./paper-supermimic.md
  - ../concepts/sim2real.md
---

# Certified SysId：通过精度与解耦约束设计人形辨识激励轨迹

## 一句话定义

通过可辨识动力学参数的归一化后验标准差与方差膨胀因子（VIF）双约束，挑选信息量高且参数间不共线的安全受限轨迹，用于 Unitree H1-2 的固定底座肢体惯量和关节项辨识，然后检验辨识前后全身动作模仿。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SysId | System Identification | 系统辨识 |
| CAD | Computer Aided Design | 几何及名义惯性参数 |
| VIF | Variance Inflation Factor | 其他变量共线性放大的方差 |
| FIM | Fisher Information Matrix | 参考噪声与回归量决定的信息 |
| MAP | Maximum A Posteriori | 后验最大值估计 |
| DR | Domain Randomization | 仿真参数随机化 |

## 为什么重要

只优化条件数可能偏向解耦但弱激励的轨迹，只优化全局信息行列式又可能忽略单个弱参数。测量时间再长也无法解除同一组信号中的参数耦合。本文用指定误差尺度和 VIF 而非单一总体指标，给出最坏参数的可解释目标。

## 核心原理

线性逆动力学回归 $\tau=Y\phi+\rho$；QR 对不可单独识别的惯性参数做基参数变换，并按CAD几何质量、惯量、关节力矩尺度归一化。参考噪声下信息矩阵 $F=Y^TY/\sigma^2$，尺度矩阵 $S$，无量纲信息 $\widetilde F=SFS$，若有先验再加其精度。标准差 $\widetilde\sigma_k=\sqrt{(\widetilde F^{-1})_{kk}}$、VIF $=\widetilde F_{kk}(\widetilde F^{-1})_{kk}$。前者代表参考噪声下精度，后者代表共线性放大。

归一化参数要求最大标准差不超过目标（臂4%、腿5%），VIF≤10；弱惯量积腿采用对角先验，不是纯观测辨识。重复相同轨迹 $F(T)=TM+P_0$ 时，M为每秒信息、P0为对角先验，方差不增而VIF不降，无先验时VIF不随时间改进；两个门槛可能没有共同可行时间。若未建模力矩残差 $\zeta$，误差投影上界同时依赖其L2范数、参考噪声和参数标准差；先验中心误差仍传播。证书不能保证真实惯量与真值偏差低于4/5%。

```mermaid
flowchart TD
    C["CAD尺度 + 可辨识基参数 + 参考噪声"] --> A["短轨迹atom信息矩阵每秒"]
    A --> M["master: 时间份额与方差/VIF目标"]
    M --> P["CMA-ES pricing: 选择新增可行atom"]
    P -->|可改进| A
    P -->|停止| S["整数排程和受限转移"]
    S --> F["完整计划重新计算双指标证书"]
    F --> R["固定底座H1-2录制effort与状态"]
    R --> I["实际增益标定 + Bayesian MAP估计"]
    I --> V["独立轨迹、力盘与模仿策略验证"]
```

Master 采用power mean/softplus平滑最大方差和VIF罚项，CMA-ES按atom的边际信息收益扩充库；存在活跃罚项或先验时并非全局凸优化，完整排程必须重新验收。作者给出对角先验单调性的数学证明及模型偏差上界，不是机器人运行证书或任意状态安全证书。

## 工程实践

H1-2 躯干固定；臂4、腿+躯干9关节的激励设计；真实500Hz日志而设计参考噪声1Nm@100Hz。无力矩传感器，利用已知负载校准effort增益，根据齿轮柔顺处理电机侧与关节侧角度、Coulomb/粘滞/负载摩擦、速度亏损与偏移；先验、对称约束和log-Cholesky物理惯量MAP确保可行性。固定的转子惯量、刚度与2ms延迟不具备后验辨识置信；手腕与脚踝未激励，不给其同等证书。公开论文附录参数表可作模型参考，官网 code/model 按钮均未公布链接，不能宣称完整模型开源。

例：在合成2变量信息矩阵（对角2、非对角1.9，先验10I）上，重复1/10/100/1000时间单位，归一化标准差约.292/.236/.162/.068，同时VIF约1.03/1.67/5.51/9.39。这个本地数值示例验证方向性，不是H1-2实测。

### 策略训练与部署条件（附录D）

人体动作AMASS转H1-2，9项连贯动作127秒。mjlab/可微世界模型方式1024 env、5000轮、4090约11min（非辨识搜索时间或实机运行时间）。策略和世界模型50Hz，10步本体历史与未来10帧参考，世界模型8步拟合、32步rollout；相同PD增益，辨识版本再含力矩增益；输出关节跟踪所用策略，源码未发布，未对具体观测索引或真机SDK作推测。关节摩擦、惯量与力矩增益是实际sim辨识差异，测量项不全部入物理模拟。

## 评测与结果

| 指标 | 作者报告 |
|---|---|
| 仿真设计时间（执行轨迹，不是搜索） | 臂74±2s，D-opt168±16、IDTD313±90；腿含先验24±3秒、IDTD57±17且3/5达到 |
| 舍入转移与物理实际 | 腿排程约28s，实际腿34s、臂110s；无先验重新优化腿约247s |
| 真机重复 | 首seed3/3两肢满足，第二seed臂误差比1.02、腿VIF11越门槛；参考白噪声与实际相关残差不符 |
| 独立轨迹力矩 RMS | CAD→SysId 臂2.51→.57Nm；腿2.59→1.29Nm |
| 力盘验证 | 静态CoP去均值7.6→1.8mm；平衡垂直力误差48.4→9.3N，侧向8.4→10.9N反而更差 |
| 真实模仿试验 | CAD/SysId × DR有无，四组15seed共60运行，全部无摔倒；单机器人单段动作 |

相同四组训练，比较 CAD 和 SysId：
- 无DR时基座位置RMS 59→33cm，线速度10.5→7.9cm/s，机械功7.8→6.9kJ（约12%）；有DR时50→33cm（Holm校正后不显著），8.8→7.6cm/s、7.1→6.7kJ（约6%）。
- 关节位置RMS无DR 8.48→8.59°、有DR8.66→8.85°，并非所有指标改善；机械功不是电机耗电量。
- 14项真仿指标中至少40/60辨识sim更接近真机；60/60机械功误差更接近（中位变化−69%）。其他辨识轨迹所得模型同样改善重放误差、相互差异很小，因此改善来源是辨识模型，不足以归因专有激励证书。

## 对比与选型

D-optimal偏整体信息量、条件数侧重相对精度/解耦、IDTD强调动力学辨识与转移；本文用明确的单参数绝对精度与耦合上限。无先验腿重新优化需要约4min，和带先验的短轨迹不能等价。实际相关噪声协方差下，作者估算达到精度要约2min腿、10min臂；并非所有实际都可几十秒标定。

## 结论

先证明辨识激励对目标参数有独立信息，再检查真实传感器/effort增益、模型偏差与独立轨迹验证。把真实关节运行频率、时延和数据协方差写入实验设计，不直接复制作者指定误差门槛或轨迹。公开参数仍不提供跨平台控制保证。

## 局限与风险

- 固定底座与低速肢体数据；真实轨迹中超过辨识速度范围少于4%时间，未证明高速、更换负载、其他机器人有效。
- 参考白噪声不是实测误差分布，腿部残差大量可重复，不能以归一化标准差等同实际精度；腿部6/16弱惯量积由先验决定。
- 质量71.4kg符合称重71.5kg（CAD67.0），力盘质量参与拟合，不算独立质量验证。
- 论文有完整数学和评测设置，但 code/model 目前 Coming soon；没有独立复现或通用真机部署。

## 关联页面

- [System Identification](../concepts/system-identification.md)
- [Sim2Real Joint SysId 实验设计](../methods/sim2real-joint-sysid-experiment-design.md)
- [Joint Actuator Parameter Identification](../methods/joint-actuator-parameter-identification.md)
- [Whole-body Motion Tracking](../methods/whole-body-motion-tracking.md)
- [SuperMimic](paper-supermimic.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [原文精读及附录](../../sources/papers/certified_sysid_arxiv_2612_33252.md)
- [官方项目页开放核对](../../sources/sites/certified-sysid.md)

## 推荐继续阅读

- [论文](https://arxiv.org/abs/2612.33252)
- [项目主页](https://gepetto.github.io/robot-motion/certified-sysid/)

---
type: entity
project_id: forceworld
arxiv: "2612.30334"
venue: ICLR 2027
project: https://forceworldsimulator.github.io/
tags: [paper, world-model, force-control, contact-rich, policy-evaluation, current-robotics, ecnu]
status: complete
updated: 2026-12-28
summary: "在 Wan 视频 DiT 中联合去噪多视角 RGB 与电机电流估计的双臂 12 维外力矩代理，将 Push-T 穿模率从 65% 降至 5%，闭环评测三类力感知策略与真机 Pearson r=0.956。"
original: ../../sources/papers/forceworld-arxiv-2612-30334.md
sources:
  - ../../sources/papers/forceworld-arxiv-2612-30334.md
  - ../../sources/sites/forceworld.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../methods/generative-world-models.md
  - ../concepts/contact-rich-manipulation.md
  - ../methods/embodied-agent-benchmarking.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# ForceWorld：联合视觉与外力矩反馈的接触世界模拟器

[arXiv:2612.30334v1](https://arxiv.org/abs/2612.30334) · [项目页（ICLR 2027）](https://forceworldsimulator.github.io/)

## 一句话定义

通过无传感器电机电流残差获取双臂外力矩监督，在预训练 Wan 视频 DiT 中联合去噪多视角视频与力 token（TARE/AMP/PACE 三机制），实现分钟级力感知策略闭环评测的世界模拟器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| NEXT | Neural External Torque Estimation | 从无接触轨迹学自由空间力矩以减出外力矩代理 |
| TARE | Temporal Additive Residual Embedding | 给帧级力嵌入加零初始化残差时序 Transformer |
| AMP | Action Modulation Path | 直接用动作向量调制力 token 的独立零初始化分支 |
| PACE | Phase-Aware Contact Emphasis | 对高负载接触时段加权的力流匹配损失 |
| MMRV | Mean Maximum Rank Violation | 衡量虚拟与真机策略排序一致性的误差指标（越低越好） |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | ForceWorld: A Force World Simulator with Visual and Force Feedback |
| 机构 | 现行机器人（Current Robotics）、华东师范大学（ECNU）、上海大学（Shanghai University） |
| 版本 / 会议 | arXiv:2612.30334v1（2026-12-18）；项目页标注 `Accepted by ICLR 2027` |
| 任务与平台 | 擦白板、开锁、削黄瓜、拧灯泡（10 Hz，每段 1+48 帧=4.8 s，双臂 12 维外力矩 + 14 维末端动作） |
| 开源状态 | 未列代码链接（截至 2026-12-28 项目页与论文均无 GitHub / 权重入口） |

## 为什么重要

在拧灯泡、开锁、削黄瓜等富接触操作中，螺纹吃力卡滞与顺畅旋入在图像上几乎没有差异。纯视觉世界模型既无法给力感知策略（如 ForceVLA、$\pi_{0.5}+\tau_{\mathrm{ext}}$）提供闭环力反馈，还经常把刚体接触画成「机械手穿模」。

## 核心原理

1. **无传感器力监督**：复现 NEXT 在无接触自由空间轨迹训练 LSTM 预测自身运动力矩 $\widehat{\boldsymbol{\tau}}^f$，操作时由电机电流换算力矩减去该估计得双臂 12 维外力矩代理 $\widehat{\boldsymbol{\tau}}^{\mathrm{ext}}_{a,t} = \mathbf{K}_a \mathbf{I}^m_{a,t} - \widehat{\boldsymbol{\tau}}^f_{a,t}$。
2. **联合视频–力共去噪**：Wan 视频 DiT 序列拼接 $N_v$ 视频 token 与 $T$ 个力 token（每采样帧 1 个，复用时间 RoPE、空间旋转置为单位阵），共享自注意力与 FFN；初始观测帧力矩作为干净锚点在每个求解步后复位。
3. **三项力专属机制**：
   - **TARE**：在帧级力 MLP 嵌入上叠加零初始化输出的时序 Transformer 残差，捕捉加载起始与持续受载等时序模式。
   - **AMP**：新增零初始化独立力–动作调制头，让力 token 直接感知动作（训练期带调制 dropout 防止过依赖）。
   - **PACE**：用训练集冻结阈值识别高负载时段 $c_t$，设权重 $w_t = 1 + \lambda_c c_t$，避免大量近零自由运动帧淹没接触误差。

## 流程总览

```mermaid
flowchart TD
  MC["电机电流 I_m - NEXT 自由空间力矩"] --> TAU["双臂 12D 外力矩代理 τ_ext"]
  IMG["多视角 RGB 观测 + 锚点力矩 τ_1"] --> TOK["Wan VAE 视频 token + TARE 力 token"]
  TAU --> TOK
  ACT["14D 双臂末端动作 chunk"] --> AMP["AMP 独立动作调制分支"]
  TOK --> DIT["共享 Wan DiT 联合流匹配去噪"]
  AMP --> DIT
  DIT --> OUT["预测多视角 RGB + 外力矩 → 喂回力感知策略闭环"]
```

## 源码运行时序图

**不适用**（截至 2026-12-28 项目页与论文未公布 GitHub 仓库或可运行实现）。

## 实验与评测

- **无传感器力代理验证**：双臂拉弹力带测试平均 Spearman $\rho = \mathbf{0.97}$。
- **四任务预测对比（vs Ctrl-World / TACO）**：
  - 视频：PSNR **17.16**（TACO 14.33 / Ctrl-World 13.44），SSIM **0.633**，LPIPS **0.341**（0.453 / 0.508）。
  - 力矩：自由运动 RMSE **0.065**（TACO 0.089），高负载接触 RMSE **0.267**（TACO 0.364，降 **26.6%**），接触 AUROC **0.846**（0.592），起始帧误差 1.89 fr（2.16）。
- **Push-T 穿模测试**：与同数据纯视觉版本相比，视觉穿模率由 **65%** 降至 **5%**，PSNR 13.16→13.97。
- **闭环策略评测**：拧灯泡中接收力矩反馈的策略 30 s 停拧，无力矩反馈的持续拧到 42 s；在 3 类策略（ForceVLA、$\pi_{0.5}+\tau_{\mathrm{ext}}$、FAWAM）× 4 任务（各真机/虚拟 20 次）共 12 组合上，Pearson **$r=0.956$**，任务平均 MMRV **0.0125**（$\pi_{0.5}+\tau_{\mathrm{ext}}$ 跨 checkpoint $r=0.941$）。

## 与其他工作对比

- 相比 **TACO**：TACO 生成局部修正片段的指尖六维力–力矩用于后训练标注；ForceWorld 建模无需专用传感器的电机电流外力矩代理，并在分钟级闭环评测中把预测力矩直接喂回策略观测流。
- 相比 **Ctrl-World**：补齐缺失的力觉反馈维度，显著提升接触约束一致性。

## 工程实践

- **无力控传感器也能做力世界模型**：凡是能读关节电流与跟踪误差的机械臂都能通过 NEXT 提取代理标签；训练数据集须包含成对成功与失败遥操作（论文按 1:1 采集）。
- **消融经验**：TARE 主要降接触 RMSE（0.317→0.291），AMP 主要降自由运动 RMSE（0.132→0.106）并改善 LPIPS，PACE 再将接触 RMSE 压至 0.273 并提高相关性 $r$。

## 局限与风险

- 监督信号为基于电流与自由空间模型减出的**外力矩代理**，而非独立高精度六维腕/指尖力传感器真值，高减速比或强摩擦关节误差需单独标定。
- 仅在 4 项双臂桌面任务验证，策略成功率仍依赖人工标注；尚未发布开源代码与数据集。

## 结论

**一句话总判：在富接触任务里，把力 token 并入视频 DiT 不只是给力感知策略补观测，它本身就能把纯视觉模拟器的物理穿模率从 65% 压到 5%。**

1. **电流减自由空间力矩够用**：$\rho=0.97$ 证明不必强等六维力传感器也能启动力世界模型。
2. **TARE / AMP / PACE 各司其职**：时序上下文管接触、直连调制管自由运动、负载加权管高力区间。
3. **成功+失败 1:1 数据配比很关键**：避免评测模拟器只学会画成功轨迹。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [ForceWorld 论文全文归档（arXiv:2612.30334）](../../sources/papers/forceworld-arxiv-2612-30334.md)
- [ForceWorld 官方项目页归档](../../sources/sites/forceworld.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [ForceWorld arXiv 原文](https://arxiv.org/abs/2612.30334)
- [ForceWorld 项目页](https://forceworldsimulator.github.io/)

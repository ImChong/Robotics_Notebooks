---
type: entity
project_id: latentbfm
tags: [paper, humanoid, behavior-foundation-model, jepa, reinforcement-learning, whole-body-control, sim2real]
status: complete
updated: 2026-12-25
arxiv: "2612.39159"
original:
  - ../../sources/papers/latentbfm_arxiv_2612_39159.md
related:
  - ./paper-bfm-zero.md
  - ./paper-bejepa.md
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/humanoid-locomotion.md
summary: "LatentBFM 用本体感知与特权全身状态的双路 TD-JEPA、共享参考二阶矩与平滑奖励读出统一冻结人形控制器的姿态、跟踪、奖励提示。"
---

# LatentBFM：潜预测行为基础模型

**原文：** [LatentBFM（arXiv:2612.39159v1）](https://arxiv.org/abs/2612.39159)，华中科技大学，2026-12-23。

## 一句话定义

以 TD-JEPA 直接学习未来特征而非 FB 的状态对比密度，用共享参考度量将多种任务转成同一球面提示，驱动冻结关节控制策略。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BFM | Behavioral Foundation Model | 行为基础模型 |
| TD-JEPA | Temporal Difference Joint-Embedding Predictive Architecture | 时序差分联合嵌入预测 |
| CPR | Conditional Policy Regularization | 条件策略正则 |
| SLERP | Spherical Linear Interpolation | 球面线性插值 |
| CEM | Cross-Entropy Method | 交叉熵搜索 |

## 为什么重要

[BFM-Zero](./paper-bfm-zero.md) 一类 FB-CPR 依赖较强的正交约束使二阶矩近单位阵。直接预测特征可减弱约束，但在线 replay 和编码器都在变化，奖励读出使用不同协方差会错配潜空间。LatentBFM 保留运动先验和在线训练，只修正表示与提示接口；训练后不需为每项任务更新权重。

## 流程总览

```mermaid
flowchart TD
    H["本体历史 h"] --> E["状态编码器 φ"]
    S["特权全身状态 s"] --> P["任务编码器 ψ"]
    E --> F["预测未来 ψ 的 TD 特征"]
    P --> G["预测未来 φ 的 TD 特征"]
    F --> A["提示条件策略学习"]
    R["固定早期 replay 状态"] --> M["反复重编码得到参考二阶矩"]
    P --> M
    T["姿态 / 8帧跟踪 / 标量奖励"] --> Y["目标特征汇总"]
    Y --> Z["参考矩阵逆与球面投影"]
    M --> Z
    Z --> A
    E --> A
    A --> J["关节目标 → PD"]
```

## 核心机制

- 双路非共享编码器：φ(h) 编码本体历史，ψ(s) 编码 mocap 对齐的特权全身状态；二者及任务向量位于半径 √256 的球面。双头 Tφ 预测未来折扣 ψ 特征，双头 Tψ 反向预测未来 φ 特征，不是一步状态重建。EMA/stop-gradient 给 TD 目标，避免预测一路时 ψ 无学习信号。正交损失 η=0.1（FB-CPR 100）。
- 任务奖励定义 r_z(s)=ψ(s)·z，动作价值由 Tφ 双头均值与 z 内积给出；CPR 判别器的截断 log-odds critic 与动作变化、关节限位、足倾斜/滑动等辅助 critic 共同优化 actor，按任务 Q 绝对值均值调节权重。
- 固定早期 replay 中有放回抽样 2,048 个物理状态；不是固定旧特征，每次更新重编码该批状态，Cref 为特征二阶矩，Mref=Cref+λC I（正则化保证可逆），z=球面投影(Mref⁻¹ ψ̄)。滚动采样专家 8 帧、replay 目标姿态或均匀球面提示，对多数 transition 重标记。
- 冻结后：姿态目标的 ψ 单点；跟踪按 50 Hz 平均未来 8 帧 ψ；标量奖励 r∈[0,1] 用 150,000 个 query successor states 的 softmax(βr) 加权 rψ，β=40 主方案。原始 OLS 用查询池伪逆而非训练参考矩阵；即便扩大查询池也不保证提示对齐。
- SLERP 在球面插值固定端点，保持范数；少样本 CEM（6 次×16 rollouts/任务）只搜索提示而非更新策略，但这不是 zero-shot。任务接口推算提示需任务编码器等；给定提示后部署仅 φ+actor，共 8.37M 参数。

## 评测

作者报告 MJLab 29 DoF G1 50 Hz，两策略约 192M 环境步；LatentBFM 用 LAFAN1 32/40 段，UFO-192M 用全 40；默认五组配对种子，两者奖励对照共享 LatentBFM replay 查询池，UFO 官方 WR10、LatentBFM WRMref(40)。

| 指标（表 I） | UFO WR10 | LatentBFM WRMref(40) |
|---|---:|---:|
| 姿态保持（30 姿态×2 初始 roll×5 seeds） | 241/300 | 270/300 |
| 862 个跟踪片段关节 RMS | 8.85° | 8.02° |
| 10 速度命令 RMSE | 0.1673 m/s | 0.1015 m/s |
| 42 技能平均奖励（非成功率） | 0.616 | 0.717 |
| 12×10s 连续速度指令峰值绝对 yaw 漂移 | 669.9° | 171.6° |
| SLERP 蹲起高度跨度 | 0.101 m | 0.220 m |

姿态成功要求 12s 回合最后 0.5s 同时满足关节 RMS≤0.25rad、骨盆高误差≤0.10m、yaw 对齐骨盆相对关键点误差≤0.15m；未见动作 120/120 vs 114/120。八种质量/惯量、摩擦或控制延迟扰动均有更低 RMSE，40ms 两者各跌一次且计入 RMSE。线性岭回归 probe 使用 10,416 训练姿态、3,024 来自九段未见于 probe 拟合的测试姿态，全状态 70 坐标 R² 0.851 vs 0.755，不能等同于控制成功率。

50M 步消融固定早期 replay 223/300，前期换 5 次 170/300、全过程换 12 次 165/300，固定 mocap 111/300；所有组仍动态重编码。冻结策略奖励 OLS 0.394、参考矩阵 Top-256 0.686、平滑权重 0.717；固定 λC=1e-3 比较同一查询池，均匀权重下换参考矩阵虽改善速度 RMSE 0.471→0.156，却令技能平均奖励 0.432→0.320；β=40 才从 0.370→0.717，37/42 技能改善。

## 工程实践

真机同一冻结 G1 checkpoint，机载编码器和策略 50 Hz 处理 5 帧本体历史+当前提示产生关节目标送 PD（不是通信实测频率或 PD 内环频率）；29 程序共记录 46 次已完成执行，并非总成功率。四静态目标五次试验的目标均权误差 6.50°；三个 reach 跟踪执行 8.21°/8.14°/8.03°；±0.80 rad/s 指令五次转向均方向正确但实际 +0.97–0.98 / −0.57–−0.42。三个完整动作同控制步比较真机/仿真相关系数 0.986/0.980/0.970，关节 RMSE 4.45°/4.22°/5.93°，不作时间重对齐；部分程序使用航向反馈，吊架全程使用但张力未测。

## 常见误区与局限

- 30/300 姿态未保持，862 跟踪片段骨盆相对 MPJPE 90.79mm（无 yaw 对齐）；没有视觉落脚选择、抓握搬运验证或闭环 latent 序列规划。
- 42 技能平均奖励是归一化标量而非百分比成功率；官方 WR10 不等同 UFO 的 FB-OLS。没有证明跨机器人通用或训练耗时。
- 截至 2026-12-25 未发现本项目公开代码、权重、训练数据或官方项目页；论文参考的 UFO 仓库及检查点属基线。未独立复现。

## 与其他方法对比

与 BFM-Zero 的强正交 FB-CPR 不同，LatentBFM 学习各向异性的潜预测表征并保留同一参考矩阵读出；对比 BeJEPA 的 Dynamic/Successor 分支，LatentBFM 两个分支各预测另一编码器的未来折扣特征。

## 结论

在相同约 1.92 亿环境步、不同训练动作数量的条件下，双路 TD-JEPA 和对齐读出改善多项控制指标；真机结果支持冻结控制器部署，但并不证明跨本体或感知地形泛化。

## 关联页面

- [人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：8 帧前瞻的提示与本体历史构成跟踪闭环。
- [人形机器人移动](../tasks/humanoid-locomotion.md)：奖励提示支持速度追踪和姿态组合；无视觉地形感知。

- [BFM-Zero](./paper-bfm-zero.md)：FB-CPR 与提示式行为基座。
- [BeJEPA](./paper-bejepa.md)：一步动态预测结合 successor 预测，强调世界锚定目标，而 LatentBFM 两路跨编码未来折扣特征与参考度量。

## 参考来源

- [原文通读归档](../../sources/papers/latentbfm_arxiv_2612_39159.md)
- [arXiv PDF v1](https://arxiv.org/pdf/2612.39159v1)

## 推荐继续阅读

- [TD-JEPA（ICLR 2026，论文引用）](https://openreview.net/search?term=TD-JEPA)：离线潜预测表征路线。
- [BFM-Zero](./paper-bfm-zero.md)：比较 FB-CPR 中的提示与正交约束。

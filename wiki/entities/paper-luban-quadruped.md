---
type: entity
project_id: luban-quadruped
tags: [paper, quadruped, locomotion, world-model, differentiable-control, amp]
status: complete
updated: 2027-01-02
arxiv: "2612.08572"
summary: "LuBan 在 PPO 初始化后，用已学残差动力学、可微接触回报与步态风格先验细化四足 Qua 的多步态控制。"
original: ../../sources/papers/luban_quadruped_arxiv_2612_08572.md
sources:
  - ../../sources/papers/luban_quadruped_arxiv_2612_08572.md
related:
  - ../methods/model-based-rl.md
  - ../methods/amp-reward.md
  - ../tasks/locomotion.md
  - ./paper-supermimic.md
authors:
  - "Leihong Xu"
  - "Kun Zhang"
  - "Zhaoyang Cai"
  - "Lei Zhang"
---

# LuBan：用已学动力学与对抗步态先验优化四足运动 | LuBan: Learned-Dynamics Unrolled Backpropagation with Adversarial Natural-Gait Priors for Quadruped Locomotion

> 署名核对（2027-01-02）：[arXiv:2612.08572v1 作者元数据](https://arxiv.org/abs/2612.08572v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

LuBan 在 [四足运动](../tasks/locomotion.md)中先用 PPO 取得可行的多步态策略，再在已学残差动力学内用短程反传改善速度、落地和下蹲表现。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 初始策略训练 |
| BPTT | Backpropagation Through Time | 通过多步想象转移向策略传递梯度 |
| CGC | Continuous Gradient Conditioning | 让接触、地形和步态风格的优化信号更连续 |
| IK | Inverse Kinematics | 用目标高度初始化部分仿真回合 |
| FK | Forward Kinematics | 计算足端速度与连杆离地距离 |

## 为什么重要

逐帧动作跟踪能稳定复现示范，但也会惩罚更长的步幅或更低的姿势。这里把接触和着地纳入[基于模型的强化学习](../methods/model-based-rl.md)，把相邻动作的协调性作为[对抗运动先验](../methods/amp-reward.md)而非逐帧目标，比只盯一项平均回报更容易发现取舍。

## 核心原理

1. **共享动作策略。** 命令步态编码器读取步态相位、频率、支撑比例和高度；自适应分支读速度指令与本体状态。两者在单位范数步态隐空间共享 12 维动作策略，自适应隐向量向批内最邻近的停止梯度命令隐向量靠拢。
2. **学习残差动力学。** Isaac Gym 的 4096 环境采集序列，按普通、优先、罕见事件混合采样；8 步自回归拟合局部状态增量与力、力矩、接触头。判别器用 10 段平地标称高度的 TOWR 示范和带标签仿真状态对训练。
3. **可微展开。** 从固定高度 PPO 初始化，热身 300 次迭代，再每轮展开 32 步想象，模拟一拍即 20 ms 的执行延迟。固定世界模型、critic 和判别器参数但保留输入梯度；对回报使用软存活权重，另以想象的 TD(λ) 目标拟合 critic。
4. **连续梯度条件。** 对运动中的命令步态，用不裁零的风格分数并随下蹲深度衰减；IK 重置先覆盖低姿态。接触部分用足端运动学及平滑碰撞代价，并在前向使用原地形栅格、反向用平滑插值梯度。自适应分支主要依靠任务回报与隐空间对齐。

```mermaid
flowchart LR
    B["固定高度 PPO 策略"] --> P["共享命令与自适应策略"]
    P --> S["Isaac Gym：IK 重置与扰动采样"]
    S --> R["常规及罕见事件回放"]
    R --> M["8 步残差动力学拟合"]
    R --> D["带步态标签的判别器"]
    T["10 段 TOWR 示范"] --> D
    M --> I["32 步想象：一拍延迟"]
    D --> C["风格、接触与地形连续梯度"]
    I --> C
    C --> P
    P --> Q["Qua 板载本体策略"]
```

## 工程实践

Qua 真机由板载 CPU 用 C++ LibTorch 执行五个 TorchScript MLP；控制输入为 IMU、关节及命令，50 Hz 策略配 200 Hz PD。作者展示同一检查点、固定增益下的五种步态与低于 0.20 m 的低姿态、侧推恢复、户外下楼与草坡行走；未给可与仿真上楼成功率并列的真机统计。

**源码运行时序图：不适用。** 未核实这篇论文作者发布可执行实现、Qua 策略权重或本体资产。上图按论文算法 1 整理，不是社区 G1 代码执行图。本次未运行训练或实机。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对照

| 论文表 IV 仿真指标 | LuBan | 对齐条件的 PPO | 逐帧跟踪 BPTT |
|---|---:|---:|---:|
| 带失败惩罚的速度 MAE | 0.189 m/s | 0.359 m/s | 0.336 m/s |
| 带失败惩罚的高度 MAE | 2.73 cm | 5.97 cm | 6.39 cm |
| 首次上楼成功率 | 46.8% | 27.5% | 45.2% |
| 失败比例 / 落地冲击代价 | 0.1% / 0.124 | 0.7% / 0.207 | 0.0% / 0.122 |

仿真同一随机种子，每条件 40 个并行环境；每双模式策略有 1,200 次速度、1,440 次高度和 2,800 次地形试验。上楼是以 1 m/s 指令首次跨过 3.5 m 的仿真口径。PPO 对照用约 4 倍微调仿真步数；这一对照不是墙钟提速测量。去掉接触梯度后，速度误差反而降到 0.161 m/s，但落地速度从 1.06 升至 1.62 m/s，说明不能只看速度误差。

## 对比

与对齐条件的 PPO 及逐帧跟踪 BPTT（表 IV）以及去掉接触梯度的消融对比如下：

- **vs 对齐条件 PPO（约 4 倍微调仿真步数）：** LuBan 将带失败惩罚的速度 MAE 从 `0.359 m/s` 降至 `0.189 m/s`、高度 MAE 从 `5.97 cm` 降至 `2.73 cm`，首次上楼成功率由 `27.5%` 升至 `46.8%`，失败比例由 `0.7%` 降至 `0.1%`，落地冲击代价由 `0.207` 降至 `0.124`（非墙钟提速对比）。
- **vs 逐帧跟踪 BPTT：** 两者首次上楼成功率（`46.8%` vs `45.2%`）与落地冲击代价（`0.124` vs `0.122`）接近，但 LuBan 用风格判别器取代逐帧惩罚后，速度 MAE（`0.189` vs `0.336 m/s`）与高度 MAE（`2.73` vs `6.39 cm`）显著更低（失败比例 `0.1%` vs `0.0%`）。
- **vs 去掉接触梯度消融：** 去掉接触梯度后速度误差降至 `0.161 m/s`，但落地速度从 `1.06 m/s` 升至 `1.62 m/s`，表明单纯看速度误差会掩盖冲击恶化。
- **vs [SuperMimic](paper-supermimic.md)：** 共同点是将梯度穿过已学世界模型展开优化，但 LuBan 面向四足 Qua 多步态与连续梯度条件，并非该人形工作复现。

## 结论

LuBan 在这套四足实验中用更灵活的风格约束换来速度和身高适应，但好处须与落地、失败及真机范围一起看。

- 判别风格不同于逐帧跟踪，故不以精确复现 TOWR 轨迹为目标。
- 确认失败惩罚如何进入 MAE，避免只统计幸存回合。
- 记录跟踪误差、冲击和实机航向，而非把仿真首次上楼成功率推广到真机。

## 局限与风险

只有本体感知使高障碍的提前判断受限；没有航向闭环时偏航误差会累计，复杂地形主要表现为自适应小跑。与 [SuperMimic](paper-supermimic.md) 的共同点是将梯度穿过已学模型；不是该人形论文的复现。也不同于同名的具身任务编排项目。

## 关联页面

- [基于模型的强化学习](../methods/model-based-rl.md)
- [对抗运动先验](../methods/amp-reward.md)
- [腿足运动任务](../tasks/locomotion.md)
- [SuperMimic 原论文](paper-supermimic.md)
- [强化学习行走纵深路线](../../roadmap/depth-rl-locomotion.md)

## 参考来源

- [论文全文归档](../../sources/papers/luban_quadruped_arxiv_2612_08572.md)

## 推荐继续阅读

- [LuBan 正文、表格和算法 1](https://arxiv.org/html/2612.08572v1)
- [作为对照的多步态潜空间研究](https://doi.org/10.1109/TIE.2024.3429576)

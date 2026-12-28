---
type: entity
tags: [paper, hkust, hitsz, ace-robotics, dexterous-manipulation, residual-rl, sim2real, contact, human-video]
status: complete
updated: 2026-12-27
project_id: dextrust
arxiv: "2612.40788"
project: https://haoxuanxu1024.github.io/DexTrust/
summary: "DexTrust 将带噪单目手物参考拆为整手共模偏移和手指/物体差分误差，用指尖力门控阶段奖励、腕偏差估计与接触前状态回放学习每视频一份残差策略；RTX 4090 单策略约 31.5 min，Wuji 真机十任务共 76/100。"
original: ../../sources/papers/dextrust_arxiv_2612_40788.md
sources:
  - ../../sources/papers/dextrust_arxiv_2612_40788.md
  - ../../sources/sites/dextrust.md
related:
  - ../concepts/contact-rich-manipulation.md
  - ../methods/residual-policy-learning.md
  - ../methods/regrind-retargeting-guided-rl.md
  - ../methods/spider-physics-informed-dexterous-retargeting.md
  - ./paper-ace-data-0.md
---

# DexTrust：在噪声手物参考中选择何时相信什么

## 一句话定义

**DexTrust（Learning Dexterous Manipulation from Noisy Hand-Object Estimates in Monocular Videos）**：单目 RGB 视频估计的手物参考不必逐帧硬跟踪；以真实仿真接触状态选择奖励信任项，腕部吸收整手低频偏差，并让 PPO 从可达的接触前状态重新探索，学习一段视频对应的灵巧手残差策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习，训练每段视频的残差策略 |
| PPO | Proximal Policy Optimization | 作者使用的策略优化方法 |
| PD | Proportional–Derivative | 跟踪残差修正后的目标配置 |
| CAD | Computer-Aided Design | 已知被操作物体的三维模型 |
| GAE | Generalized Advantage Estimation | 优势估计，训练超参 |
| SO(3) | Special Orthogonal Group in 3D | 腕旋转偏差组合的几何空间 |

## 为什么重要

- 单目图像深度模糊和遮挡导致示范估计误差，尤其在接触附近；仅用更贵的精确重建不是唯一解。
- 误差的物理意义随接触发生改变。接近时整手偏移主导可达性，抓握后手指局部误差最容易破坏接触。让动作跟踪目标响应接触条件，避免用高权重追不可信的参考。
- 减少反复从首帧探索，不是把完整轨迹缓存当训练数据；这是每视频独立训练的 RL，而不是 30 分钟训练一个通用灵巧操作模型。

## 核心原理

### 三个模块

| 模块 | 机制 |
|---|---|
| Contact-gated reward trust | 拇指及其余至少两个手指在表面邻域（3.5 cm）有 ≥0.5 N 接触力时 gate 从 0 锁存至 1。接触前物体跟踪权重为 0、腕弱跟踪，重点缩短模拟指尖到物体表面距离；接触后重点追平滑物体线速度 / 角速度（信任系数 1 / 0.8），腕及物体位置降为 0.1；接触、掉落、动作平滑等项仍参与 |
| Action-side bias correction | 腕平移残差沿视线/垂直视线可修正幅度为 6:1，慢偏差独立用 Kalman 滤波（接触前指尖到参考物体壳体的几何创新、接触后模拟腕和参考腕差值），旋转偏差在 SO(3) 组合；再叠每步策略残差 |
| Pre-contact state replay | 每并行环境保留一个本策略到达的未接触且近物体、物体静止的状态，缓存偏差；从该状态或首帧初始化；初始概率 0.5，迭代 100–240 线性衰减为 0；测试仅从首帧开始 |

训练期间估计共模和差分误差的真值分析不作为 policy 输入；仿真物体位姿只作为 critic 特权观测。物体参考速度来自中心时间窗平滑的轨迹，而非现场实时 RGB 重建。

```mermaid
flowchart TB
  rgb["单目 RGB 视频 + 已知物体 CAD"]
  est["HaMeR 手姿态 + MegaPose 物体位姿"]
  ref["重定向为机器人腕/指参考\n平滑物体运动"]
  bias["腕慢偏差 + 视线方向残差尺度"]
  actor["每视频 PPO 残差 actor\n本体状态 + 参考 + 指尖力"]
  target["参考 + 腕偏差 + 残差"]
  sim["物理仿真 / PD 目标"]
  gate["仿真指尖接触门控"]
  reward["接触前接近物体\n接触后跟踪平滑物体趋势"]
  replay["近物体可行未接触状态缓存"]
  real["冻结策略迁移真机\n本体 + 参考 + 接触力"]
  rgb --> est --> ref --> bias --> target
  ref --> actor --> target --> sim
  sim --> actor
  sim --> gate --> reward --> actor
  sim --> bias
  sim --> replay --> sim
  actor --> real
```

### 训练与运行

PPO Actor/Critic 四层 MLP （1024, 512, 256, 128 ELU），仿真物体位姿特权信息仅 critic 可用。参考动作先加在线腕偏差，再加缩放后的残差（旋转采用组合），PD 跟踪：q_target = q_ref ⊕ bias ⊕ scale × action。Isaac Lab 2.3 / Isaac Sim 5.1；6,144 环境 × 300 iterations × 24 控制步（名义 44,236,800 samples）；固定 lr 5e−5，折扣 0.998、GAE 0.95，clip 0.2、entropy 0.002。

训练中 policy 30 Hz；Wuji（20 指关节）120 Hz 物理（4 步/策略步），XHand（12）/ Inspire（6 执行指关节）480 Hz（16 步/策略步），仿真腕均浮动 6-DoF，指尖有接触传感。真机部署论文未给出完整底层控制频率和传感器接口，不能直接视作同一频率。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 香港科技大学（HKUST）、哈尔滨工业大学深圳（HITSZ）、大晓机器人（ACE Robotics） |
| 资源 | arXiv:2612.40788v1 (2026-12-24)；[项目主页](https://haoxuanxu1024.github.io/DexTrust/) |
| 输入 | 单目视频的估计参考、已知物体 CAD；执行 actor 本体状态 + 参考 + 指尖接触力 |
| 输出 | 腕 SE(3) 与指关节残差；低频腕偏差与动作基底组合 |
| 实机 | Tianji 机械臂、第一代 Wuji Hand、GoPro 30 fps 示范视频 |
| 计算 | 单 RTX 4090 仿真训练每策略 31.5 min；其余比较 RL 方法 1.4–8.9 h，同 GPU |
| 开放状态 | Code 按钮指向 [DexTrust 网站仓库](https://github.com/HaoxuanXU1024/DexTrust)；仅核实 gh-pages 展示实现，未核实算法、策略权重或真机部署源码（2026-12-27） |

## 实验与评测

### 三种手模拟估计参考（Table 1）

DexYCB 45 段 / TACO 30 段，C2Dex relaxed criterion：物体轨迹位置误差不超过 0.10 m、姿态不超过 1 rad；无效或不完整失败，每策略一次测试。下列不是抓取真机成功率。

| 方法与手（估计轨迹输入，除 C2Dex RGB 端到端） | DexYCB | TACO |
|---|---:|---:|
| C2Dex / Inspire，原论文 RGB 入口数值 | 57.8%（26/45） | 26.7%（8/30） |
| REGRIND / Wuji | 4.4%（2/45） | 3.3%（1/30） |
| ConTrack / XHand | 26.7%（12/45） | 23.3%（7/30） |
| DexTrust / Inspire | 82.2%（37/45） | 50.0%（15/30） |
| DexTrust / Wuji | 82.2%（37/45） | 46.7%（14/30） |
| DexTrust / XHand | 80.0%（36/45） | 43.3%（13/30） |

### 消融和误差

Wuji DexYCB 45 任务完整方案 82.2%；去 gate 62.2%，去视线扩展 64.4%，去偏差估计 64.4%，去 replay 77.8%。附录 E 另有 42 个共同任务 lift 统计，2.20 s 内连续三帧抬升 ≥5 cm 为 34/42 vs 27、28、27、33/42；这是 lift 发生率，不是闭环保持或训练收敛。

42 个有接触时刻的 DexYCB 序列（不同时间 bin 21–42 条），视线偏差前/后 3.7/4.0 cm，横向 0.6/0.3 cm；接触后物体角速度估计误差 0.93 rad/s vs 真实速度 0.77 rad/s。平滑趋势降低误差，仍是离线关联统计。

### 真机（Table 4）

十任务各十次共 **76/100**：四任务 9/10，浇水和熨衣 8/10，倒水和接杯 7/10，叠块和切豆腐 5/10。按每项 task-specific 全动作完成判断，工具/流体/软物体验证不能直接替代多物体新任务泛化测试。

## 结论

**让物理接触决定应该相信参考中的哪部分，比强制跟踪所有估计姿态更稳健。**

1. 共模偏移用腕修正，差分误差通过手指残差与真实接触解决；主动保留不同误差来源。
2. Gate 消融降约 20 个百分点，腕两项各约 17.8 点，是其特定 45 任务、单次训练条件下最大影响项。
3. Replay 降少量成功率但可减少无意义重复接近；只从实际可达状态回放，测试从首帧复核。
4. 半小时为每视频/任务训练的成本，不是整个模型或参考重建的耗时；迁移三种手要分别训练。
5. 真机成功率 76% 来自特定十任务，仿真容差和真机完成标准是两套评估；需要独立核对传感器、控制周期、CAD/参考标定与安全边界。

## 与既有方法对比

Table 1 同时涉及多个手型及参考入口，应按各自组合解读成功率。ACE-Data-0 控制物体参考为同一 OptiTrack 轨迹，只改变手参考 K=1/2/3/4/5/6/8 视图，三任务平均 K1 80.5%、K8 99.7%，REGRIND 0%、99.0%；每任务/配置 128 仿真 replicas，成功阈值 10 mm 与 1 rad；附录 D 的额外四任务并非严格单调（茶杯 K4 28.9% < K1 75.0%）。

## 工程实践

| 项 | 复现建议 |
|---|---|
| 参考预处理 | 校验相机坐标、物体 CAD、重定向轴向；分开统计平移共模误差、指尖差分误差及平滑物体速度 |
| 基线 | 控制手形、参考、任务和 300 iteration 预算；保留 gate、bias、replay 四项消融 |
| 现实移植 | 检验指尖力测量的定标、触碰阈值、锁存、采样与反馈新鲜度；保持控制器与执行器接口一致 |
| 源码运行时序图 | **不适用**：公开链接是静态展示页（包括运动学动画），未核实 RL 训练、部署程序和权重，上图仅论文数据流 |

## 局限与风险

- 一视频一策略，已知对象 CAD 与仿真建模；未证明跨形态零样本通用策略。
- 仅仿真中可计算精确接触与特权物体姿态；真实传感器噪声、误触、阶跃丢失和可达性仍需验证。
- 接触门控锁存只有一次阶段转换，不直接覆盖多次释放和重抓的任务。
- 当前官方主页可访，网站仓库非算法实现；未发布可核实模型权重，不能独立复现论文数字。

## 关联页面

- [接触丰富操作](../concepts/contact-rich-manipulation.md)

- [残差策略学习](../methods/residual-policy-learning.md)
- [REGRIND](../methods/regrind-retargeting-guided-rl.md)
- [SPIDER](../methods/spider-physics-informed-dexterous-retargeting.md)
- [ACE-Data-0](./paper-ace-data-0.md)
- [接触丰富操作纵深路线](../../roadmap/depth-contact-manipulation.md)
- [运动重定向纵深路线](../../roadmap/depth-motion-retargeting.md)

## 推荐继续阅读

- [DexTrust v1 原文](https://arxiv.org/html/2612.40788v1)（Appendix A：训练参数；B–E：评测协议；F：真机）
- [官方项目页](https://haoxuanxu1024.github.io/DexTrust/)

## 参考来源

- [论文原文归档](../../sources/papers/dextrust_arxiv_2612_40788.md)
- [官方项目页归档](../../sources/sites/dextrust.md)

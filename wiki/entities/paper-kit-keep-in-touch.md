---
type: entity
project_id: kit-keep-in-touch-arxiv-2612-37691
tags: [paper, stanford, loco-manipulation, motion-retargeting, contact, differentiable-world-model, humanoid, unitree-g1]
status: complete
updated: 2026-12-27
arxiv: "2612.37691"
project: https://hojjunekim.github.io/kit/
original:
  - ../../sources/papers/kit_arxiv_2612_37691.md
sources:
  - ../../sources/papers/kit_arxiv_2612_37691.md
  - ../../sources/sites/kit-keep-in-touch-project.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./paper-steerwbc.md
  - ./paper-supermimic.md
  - ./nvidia-sonic.md
  - ./paper-hrl-stack-03-omniretarget.md
  - ./paper-grail.md
  - ./paper-recontact.md
  - ../../roadmap/depth-loco-manipulation.md
summary: "KIT 用物体相对接触记录贯通生成视频重建、接触感知重定向和可微世界模型残差学习；分别评价末态交付与全程指定抓握的负荷和几何。"
---

# Keep-In-Touch（KIT）：从生成视频保留任务关键接触的人形移动操作

## 一句话定义

用一次生成式人类演示中的接触位置、部位及时间信息共同约束人体重建、机器人重定向和多物体世界模型训练，避免策略最终搬到了箱子却没有学习示范握法。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| KIT | Keep-In-Touch | 统一物体相对接触目标的学习流程 |
| UMR | Unified Motion Retargeting | 人体向机器人初始参考重定向 |
| PPO | Proximal Policy Optimization | 同预算及扩展预算比较基线 |
| PD | Proportional-Derivative | 本体关节控制中残差目标的标度 |
| MLP | Multi-Layer Perceptron | 残差 actor、世界模型、力头及 critic |

## 为什么重要

复杂全身任务会把端到端结果与中间物理行为混在一起。搬箱并牵引小车时，最终物体到达目标不说明手曾按示范握住把手；甚至用前臂挤压也可能搬到目标。KIT 在生成参考时保存手与物体的多段接触，训练时联合约束接触负荷与几何，评测时独立统计这两项。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 斯坦福大学（Stanford University）、Rovo Labs |
| 作者 | Hojune Kim、Vishal Subbiah、Kota Kondo、Evonne Johnson、Timothy Chen、Mac Schwager |
| 论文 | 2026-12-22 arXiv v1 |
| 本体 | Unitree G1 + Dex3-1 |
| 公开状态 | 2026-12-27 复核项目页仍仅 Coming soon；没有核实 KIT 专属源码、模型或数据 |

## 核心原理

**1. 从视频提取接触记录。** 输入一张场景图、指令和已测量物体尺寸，并指定各物体使用哪只手及是否允许载具倾斜。由 GPT-6 Sol 扩展任务提示、MiniMax H3 Max 生成视频，SAM 3D 获物体 mesh 并对齐真实尺寸，GVHMR、HaMeR、FoundationPose 等估人体手部及物体状态。接触记录 c=(b,k,Tc,Gc) 指身体部位、对象、时段与对象坐标系下的相对位姿；地面用世界系。手部接触自动估计考虑距离（3cm，允许沿相机射线不确定性）、相对速度<0.5m/s 和断续时间阈值，且需人工核对；行李箱的接触段手动标注。优化 B 样条身体修正，平衡关键点、接触误差、穿透和平滑。

**2. 保持接触重定向。** UMR 得到 G1 参考，先保足底、关节限位、速度和避碰；将手掌/手指目标拟合到 Dex3，Gauss–Newton 优化上肢和腰部（通常固定根与腿，购物车最后小幅修正骨盆）。用 MotionBricks 修改初始布局的接近段，刚性变换伸手/抓取参考后平滑接回原释放动作，拒绝运动学/碰撞不可行布局。不是任意新物体形状的零样本适配。

**3. 以可微模型训练有限残差。**

| 数据 | 论文披露的接口 |
|---|---|
| SONIC 输出 | 29 维归一化关节目标，冻结跟踪器 |
| 残差 actor 观测 | 10×193 观测、10 帧未来参考编码成 32D、32D 形状嵌入；193 含身体/手关节状态、陀螺仪/重力、上一动作、对象相对骨盆位姿及年龄/有效性、骨盆跟踪误差、tracker command |
| actor 输出 | 29 个身体关节修正与左右手各 1 个 closure 修正，共 31 |
| 动作限制 | 身体修正 β tanh(u/β)，β=2；关节标度 0.25 τmax/k（rad），不是直接的执行器力矩命令；手指固定协调，不独立直接规划所有手指 |
| 世界模型 | 3×2048 MLP（SiLU/LayerNorm），输入状态、动作、随机动力学、延迟；预测根、43 关节、物体位姿/速度增量 |
| 接触头 | 256–128 MLP + sigmoid，预测 body–object 对压缩负荷 min(f/1N,1)，不是仅有碰撞的二值标签 |
| 学习 | 8 步递归 dynamics loss；32 步展开想象回报、训练时固定当前世界模型、接触头与 SONIC 权重对 actor 反传；critic 用模拟数据拟合 |

损失由跟踪、负荷、手部落点/腕姿与命令代价共同组成。抓握剩余时间已无法达成负荷覆盖阈值则训练提前终止；测试关闭该提前终止以独立衡量物体交付。可微训练建模的目标是在学可执行技能，不是把真实接触过程解析式微分。

## 流程总览

```mermaid
flowchart TD
    Input["场景图、指令、已测物体尺寸"] --> Video["生成一条人体操作视频"]
    Video --> Recon["人体与物体三维重建"]
    Recon --> Contact["共同接触记录 b k Tc Gc"]
    Recon --> Fit["接触约束的 B 样条修正"]
    Contact --> Fit
    Fit --> Retarget["UMR 和腰臂接触精化"]
    Contact --> Retarget
    Retarget --> Layout["变初始布局与接近参考"]
    Layout --> Sonic["冻结 SONIC 跟踪器"]
    Layout --> Actor["任务条件残差 actor"]
    Sense["机器人、物体反馈"] --> Actor
    Sense --> Sonic
    Actor --> Actions["29 身体修正 + 2 closure"]
    Sonic --> Actions
    Actions --> Sim["MuJoCo Warp 仿真"]
    Sim --> WM["多物体可微动力学与接触头"]
    WM --> Return["想象轨迹跟踪与接触回报"]
    Contact --> Return
    Return -. "反向更新残差 actor" .-> Actor
```

## 源码运行时序图

**不适用**：论文给出架构、实验参数与训练协议，但截至核对日 [项目页](../../sources/sites/kit-keep-in-touch-project.md) 只显示 Coming soon，未列 KIT 的可运行官方仓库。上图依据论文 Fig.2 和 §III，不是从上游实现推断的 KIT 运行时序。

## 评测

三种载具为手推车（truck，右手倾斜拉动）、行李箱（suitcase，左手拉动）和购物车（cart，双手推）。每任务一段生成视频，256 训练、48 验证、64 测试布局；测试通常每布局五个相同物理条件抽样，共每个固定策略每项 320 trials，两个作者适配原奖励基线各 64 trials。单箱站立、跪姿与坐姿三项另作实机演示。

- Delivery：机器人直立结束，两个对象均在各自目标 10cm 内，位移≥参考 90%，位置/姿态 RMS 误差小于 8cm/0.4rad。
- Grip fidelity：每个 hold 首尾裁各 0.5s，指定区域内 1N 压缩负荷至少 80%；几何按 25Hz 检查，至少 80% 帧掌心距指定表面≤5mm，把手附加一个手指垫距≤5mm及接触法向夹角≥90°。这不是一般六维 force closure 的证明。
- Success：所有交付、负荷与几何检查均通过。Contact coverage 是跨 hold 的几何覆盖率，交付失败计零，定义不同于成功率。

## 与 OmniRetarget 和 PPO 对比

作者表 II（%）：

| 方法 | Truck delivery / success | Suitcase delivery / success | Cart delivery / success |
|---|---:|---:|---:|
| KIT | 98.4 / 88.1 | 98.1 / 92.5 | 93.4 / 83.8 |
| 同 learner/reward，OmniRetarget 参考 | 89.7 / 47.5 | 98.1 / 17.2 | 94.1 / 75.9 |
| 去手部接触精化 | 93.1 / 47.5 | 95.6 / 93.1 | 15.6 / 0 |
| 去训练接触监督 | 99.4 / 0.3 | 96.2 / 32.2 | 96.2 / 0 |

表 I 多物体参考 99.3% 手帧满足接触/穿透几何、225 个无外承托搬运参考帧满足作者摩擦锥近似判据（未考核执行器限制）。OMOMO 112 序列独立参考检查 80 条通过，三次求解失败计失败。PPO 同 38.5M transitions 测试没有完整双对象 delivery；扩展 PPO 修改环境数量和探索等条件后验证首次交付需约 10.4–17.6 倍 transitions，这不是一组严格同配置算力加速试验。

## 结论

关键贡献是统一接触目标贯通多阶段训练，并证明抓握忠实度会显著改变单纯终态交付的策略排序。

- 行李箱交付都 314/320，但严格成功 92.5% 对 17.2%；平台 SDK 应保存两种指标和同一配对任务条件，不只报总成功。
- 接触 refinement 对 shopping cart 有关键作用，行李箱单项则未见增益；不可按平均结论跳过分任务消融。
- 固定 SONIC 由任务残差补充接触操作，验证的是逐技能训练，不是一个通用多任务 checkpoint。
- 每任务单视频但依赖已测尺寸、人机分配及接触审核；并非完全无先验的端到端视频迁移。
- 50Hz 是策略更新，500Hz 是关节目标发送，未披露电机 PD 环频率；硬件依赖外部位姿测量，不能宣称纯视觉 G1 自主执行。

## 工程实践

400Hz MuJoCo Warp、50Hz policy、1,024 并行环境、15,000 updates（约 38.5M transitions），每个 KIT 策略在一张 RTX PRO 6000 Blackwell 上平均训练 2.7h。真机采用 offboard CPU 与 OptiTrack。当前只可用论文复核设计、表格和接口；未发布复现入口。优先在仿真中固定布局，开展同一阶段负荷/几何/交付三项验收，记录漏握、物体偏离和终止原因后再判断是否值得跟进源码。

## 局限与风险

- 依赖已知物体尺寸及初始示范，未见物体几何和大幅不同视频的泛化仍缺验证；遮挡下需人工标注。
- 手部测试不能完全反映身体其他部位支撑，参考可行性线性规划也未施加执行器限值。
- 单视频加参考布局变体、固定每任务 policy，不等于未经训练的新任务能力。实机只展示六技能，未报告重复统计。

## 关联页面

- [SteerWBC](paper-steerwbc.md)：稀疏关键点通用全身执行器，以位置和姿态误差为主；KIT 以逐任务残差维持指定接触、负荷和握法。追踪精度与物体交付/接触成功不同，KIT 未使用 SteerWBC，不可假设二者直接互换。

- [移动操作](../tasks/loco-manipulation.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [机器人动作重定向](../methods/robot-motion-retargeting-workflow.md)
- [SuperMimic](paper-supermimic.md)：多物体与接触负荷扩展的基础。
- [SONIC](nvidia-sonic.md)：冻结跟踪基座。
- [OmniRetarget](paper-hrl-stack-03-omniretarget.md)、[GRAIL](paper-grail.md)、[ReContact](paper-recontact.md)：接触保持及生成参考的比较路径。
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [原文 v1 与附录核对](../../sources/papers/kit_arxiv_2612_37691.md)
- [官方项目页开放状态](../../sources/sites/kit-keep-in-touch-project.md)

## 推荐继续阅读

- [KIT 论文](https://arxiv.org/pdf/2612.37691v1)
- [SuperMimic 论文](https://arxiv.org/abs/2610.28480)

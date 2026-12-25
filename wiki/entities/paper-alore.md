---
type: entity
project_id: alore
arxiv: "2602.04214"
doi: "10.1109/TRO.2026.3747611"
venue: IEEE Transactions on Robotics
project: https://zhihaibi.github.io/Alore/
code: https://github.com/Zhihaibi/ALORE_Legged_Manipulator
tags: [paper, quadruped, loco-manipulation, whole-body-control, task-planning, hkust-gz]
status: complete
updated: 2026-12-24
summary: "ALORE 在固定四足 WBC 上学习抓持后物体平面速度控制，用交互图、速度估计与分层规划完成家具重排；公开实现默认贪心规划、论文实际 checkpoint 未见。"
related:
  - ../tasks/loco-manipulation.md
  - ../concepts/whole-body-control.md
  - ../concepts/graph-neural-network.md
  - ../methods/ppo.md
  - ../methods/hierarchical-reinforcement-learning.md
  - ./paper-robotmover.md
  - ./paper-foundationpose.md
original:
  - ../../sources/papers/alore-arxiv-2602-04214.md
sources:
  - ../../sources/papers/alore-arxiv-2602-04214.md
  - ../../sources/sites/alore.md
  - ../../sources/repos/alore.md
---

# ALORE：足式移动操作中的自主大件重排 / Autonomous Large-Object Rearrangement with a Legged Manipulator

## 一句话定义

用一个训练于多种已抓持物体的速度策略，叠加冻结的四足全身控制和任务/运动规划，让 Unitree B2 + Z1 推拉而非举起大型家具，并将物体姿态闭环追踪到给定目标。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 底层协调足式底座与臂操作 |
| ICR | Interaction Configuration Representation | 机器人—物体交互配置表示 |
| IG | Interaction Graph | 底座、臂、末端和物体交互图 |
| GNN | Graph Neural Network | 交互图聚合与编码 |
| TAMP | Task and Motion Planning | 排列/分配与连续轨迹规划 |
| PPO | Proximal Policy Optimization | 高层训练 |
| BnB | Branch and Bound | 分支定界搜索 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Zhihai Bi、Yushan Zhang、Kai Chen、Guoyang Zhao、Yulin Li、Jun Ma |
| 机构 | 香港科技大学（广州） |
| 原文 | [arXiv:2602.04214v1](https://arxiv.org/abs/2602.04214v1)（2026-02-04，20 页）；[IEEE T-RO Early Access](https://ieeexplore.ieee.org/abstract/document/11754044)（2026-10-26，pp.1–21） |
| 本体/感知 | Unitree B2 四足 + Z1 机械臂，Livox Mid360 / D455，机载 i7；长距离例需 AprilTag |
| 开放资料 | [项目](https://zhihaibi.github.io/Alore/) · [主仓](https://github.com/Zhihaibi/ALORE_Legged_Manipulator) · [底层 WBC 相关仓](https://github.com/Zhihaibi/Interactive-Navigation-for-legged-manipulator/tree/main/low_level_WBC) |

## 为什么重要

直接把物体速度换算为四足底座速度，会忽略接触、臂力矩限位和物体翻倒。已有抓取后，物体需要的是相对于自身的速度目标，机器人必须选择能同时满足行走、臂构型与物体稳定的运动。ALORE 把“抓哪个、去哪、如何接近”分离到规划，RL 聚焦“抓住以后怎么沿路径移动”。它不是一套任意物体/任意机器人的通用操作模型。

## 核心原理

1. **任务分解（§III/VI）：** 输入粗略物体位置、目标 SE(2) 位姿和已知可抓区域。访问排列、目标分配、碰撞自由轨迹共同决定完成时间；进入粗略目标 5 m 内检测与精化抓点。抓前用三个圆近似机器人、抓后加一个物体圆，地图同步更新抓持物体状态。
2. **分层训练（§IV）：** 已训练 WBC 固定，论文低层输入机器人本体状态、末端位姿与底座速度命令、历史潜变量、步态参数；输出 18 关节目标，PD 执行。高层接收物体三维平面速度目标，输出三维底座速度及六臂关节增量。训练 900 并行环境（椅/桌/箱各 300），对象质量 5–15 kg、摩擦 0.1–0.6；预置抓持，姿态异常或失去抓持重置。RTX 4080 / 10000 iter 约 6 h，非 3070 实测。
3. **交互与速度（§V）：** 9 节点（底座、六臂关节、末端、物体），15 维节点和七维边送两层 EdgeConv，再全局池化映射成 128 维；LSTM+MLP 由本体历史预测物体速度三分量，仿真真速度仅用于监督。姿态/非期望碰撞、扭矩与加速度纳入奖励，不能将奖励约束理解为形式化安全保证。
4. **控制频率与索引（源代码）：** 论文 Alg.1 的 50 Hz 高层 / 200 Hz 低层是训练设计。发布训练中 physics dt=5 ms、decimation=4；发布真机脚本名义 20 ms 循环依次调用两层，每层网络不是已实测 200 Hz。高层 70 维当前特征索引（0-based 半开区间）：[0:18] q、[18:36] dq、[36:38] roll/pitch、[38:41] 机身角速度、[41:50] 上次动作、[50:53] 物体速度命令、[53:60] 末端位姿、[60:67] 物体位姿、[67:70] 类别槽；当前+10 历史帧=770。训练的速度估计重复 11 次及 128 维 GNN 特征再形成 931 维 MLP 输入。训练和实发 TorchScript 入口需分开验收。

### 流程总览

```mermaid
flowchart TD
  goals["给定物体粗位置、抓取区、目标位姿"] --> task["访问顺序、目标分配"]
  perception["定位与物体位姿估计"] --> motion["粗到细运动规划"]
  task --> motion
  motion --> grasp["预抓轨迹与抓取"]
  grasp --> path["物体轨迹与速度命令"]
  path --> high["高层物体速度策略"]
  obs["本体状态、物体位姿"] --> icr["ICR：交互图编码"]
  obs --> vel["LSTM 速度估计"]
  icr --> high
  vel --> high
  high --> low["冻结低层 WBC 与关节目标"]
  grasp --> low
  low --> robot["B2 + Z1 闭环执行"]
  robot --> obs
  robot --> perception
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Per as 感知节点
  participant Fsm as Deployment FSM
  participant Plan as ROS plan_manager
  participant B2 as B2 Controller
  participant Arm as Z1 控制节点
  Per->>Fsm: /env_obs
  Per->>B2: /env_obs
  Fsm->>Plan: /task_plan/poses
  Plan-->>Fsm: /task_plan/results
  Fsm->>Plan: /planner_start_pose 与 /planner_goal_pose
  Plan-->>Fsm: 可视化路径 marker
  loop 抓前、抓持后、释放
    Fsm->>B2: /b2z1_control_data
    B2->>B2: high_policy 与 low_policy
    B2-->>Arm: arm_target_pos
    B2-->>B2: DDS rt/lowcmd 发送腿命令
    B2-->>Fsm: /b2z1_cur_joint
  end
```

以公开 `Deployment/object_arrangement_fsm.py`、`B2_deploy/deploy_real_b2z1_obj.py` 和 `plan_manager.hpp` 的真实 ROS 话题为边界，而非把论文算法自动等同于该程序：任务回调默认是 Greedy，BnB 调用注释；已实现 BnB 也固定物体—目标配对、JPS 路长，不等同论文联合分配和时间优化。

## 实验与评测

| 指标（arXiv v1） | 结果 | 条件 |
|---|---|---|
| 三仿真场景 Table VIII | Office 96.7%、Library 93.3%、Warehouse 96.7% | 每条件 10 次，完成且无碰撞；桌抓取易因低层末端误差失败 |
| 真机多物体 | 桌 12 kg、箱额外负载 6 kg、椅 8 kg | 单一抓持后策略，物体位姿用动捕；Z1 额定载荷 2 kg，物体是在地面推拉 |
| 真机 32 椅 | 连续 8 轮近 40 min，无失败；四椅示例 233 s | 动捕提供物体位姿；成功阈值位置 <0.3 m、朝向误差 <45°；32 次重排并非 32 种新物体 |
| 真机单椅约 40 m | 约 272 s，狭窄通道与多地面通过 | 机载感知，近处仍需贴 AprilTag；非 32 次无外部感知复现 |

## 与 RobotMover 和贪心规划对比

| 指标（arXiv v1） | 结果 | 条件 |
|---|---|---|
| 仿真速度跟踪 Table IV | 聚合 MAE 0.0486、SD 0.0319；RobotMover 0.0725/0.0534；无低层 WBC 未完成 | 三类各 30 环境，聚合线/角速度不同单位 |
| 八字路径 Table V | 最大/平均误差 0.0764/0.0241 m，267 s；RobotMover 0.162/0.0422 m、283 s | 12×6 m，0.3 m/s 参考速度；不转述与原表不一致的降幅 |
| 三类四物任务规划 Table VII | 箱 224 vs 232 s；椅 154 vs 166 s；桌 191 vs 221 s | 相对于贪心，固定起始和目标，单连续运行对照 |

## 结论

ALORE 的实用价值是把已抓持物体的速度控制抽象为可供多目标导航使用的模块，而不是在低层全身控制器上直接堆一个更大的端到端模型。

- **先验效益：** 不使用预训练 WBC 的训练对照失败，先保证运动基座能跟踪命令再学接触控制。
- **闭环接口价值：** 物体速度误差及图表示消融同时退化，但不构成全部未知家具的安全保证。
- **验收口径：** 四椅/32 次长时实验与单椅 40 m 自主试验的外部感知条件不同，不应合成总体零失败率。
- **复现关键：** 先核对配置/权重、规划求解器实际调用及观察字段，再评估完整任务；当前代码公开度不足以直接重跑论文全部实验。

## 工程实践

- 训练入口见[代码归档](../../sources/repos/alore.md)：Isaac Lab Direct 任务、定制 RSL-RL、需外部资产和冻结 WBC checkpoint。任务注册模块名与实际 env 文件名不同，默认仅 3 环境、flat 6000 iter，不是论文 900/10000；actor 横向速度裁剪为零。
- 实发 B2 配置请求 `B2Z1_78000_KP360_KD5.pt` 和 `physical_policy_vel_002.pt`，主仓固定提交树未见这些 checkpoint；独立低层仓有 57000/KP350 的模型，不证明与论文完全兼容。实际真机代码桌/箱位置固定、物体四元数和类别槽置零，需先确定具体版本与训练一致性。
- 验收时先隔离仿真做低层命令跟踪、高层仅接触后速度跟踪，再跑 FSM 多物重排；对轮式/滑动家具分组报告误差和掉抓，真机另做人类监护、急停与夹持验证。未独立运行官方闭环或重现指标。

## 局限与风险

粗略初始位置、目标位姿和可抓区域是给定信息；泛化主要是相似交互结构，滚动/滑动摩擦差异会严重影响推拉效果。官方 IEEE 21 页 Early Access PDF 访问受限，技术数字来自已通读 arXiv v1，不假设两版逐字相同；视频标签和作者指标未逐帧独立计数。公开代码能审计接口与部分模型/规划实现，主仓权重、外部资产、完整评测原始数据及默认配置一致性未验证。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [全身控制](../concepts/whole-body-control.md)
- [GNN](../concepts/graph-neural-network.md)
- [PPO](../methods/ppo.md)
- [分层强化学习](../methods/hierarchical-reinforcement-learning.md)
- [RobotMover](paper-robotmover.md)：人—物示范交互链速度控制的直接对照，抓取和任务链条件不同。
- [FoundationPose](paper-foundationpose.md)：ALORE 的六维物体位姿子模块。
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [arXiv v1 原文阅读归档](../../sources/papers/alore-arxiv-2602-04214.md)
- [官方项目页](../../sources/sites/alore.md)
- [官方代码与低层关联仓](../../sources/repos/alore.md)

## 推荐继续阅读

- [ALORE 项目主页](https://zhihaibi.github.io/Alore/)
- [IEEE T-RO Early Access DOI](https://doi.org/10.1109/TRO.2026.3747611)
- [低层 WBC 相关实现](https://github.com/Zhihaibi/Interactive-Navigation-for-legged-manipulator/tree/main/low_level_WBC)

# 四足机器人：从动力学建模到强化学习 — 课程大纲

- **类型：** course
- **官方课程页：** [深蓝学院课程 932](https://www.shenlanxueyuan.com/course/932)。原入口 [858](https://www.shenlanxueyuan.com/course/858) 已重定向至此。
- **通读：** 已完成
- **核对范围：** 2026-12-12 通读主办方公开课程介绍、课程定位、讲师、先修与八章目录。未访问受限讲义、视频或项目材料，未运行课程实验。
- 2026-12-21 复核 932 页的八章目录和四项实践宣传卡，归档沿用八章目录中的六项编号。
- **收录日期：** 2026-06-23（初稿；本次以主办方公开课程表覆盖旧四项目编号）
- **一句话说明：** 以机器人建模、系统辨识、PPO、域随机化、实机迁移和感知导航为主线，官方目录列出六个 Project。

## 官方公开大纲

### 第1章: 导论：四足控制的演进

- 第1节: 四足控制技术：有模型MPC vs 无模型RL
- 第2节: MPC 与 RL 的能力边界
- 第3节: 可微物理仿真引擎 MJX

### 第2章: 机器人建模：URDF与浮动基座动力学

- 第1节:  旋转表示与浮动基座坐标
- 第2节: 正向运动学与几何雅可比矩阵
- 第3节: 浮动基座刚体动力学
- 第4节: URDF 与 MJCF 字段解析
- 第5节: 本章小结
- 第6节: Project 1：仿真环境搭建与动力学验证

### 第3章: 模型精度与系统辨识

- 第1节: URDF 参数精度评估：辨识边界与参数筛选
- 第2节: 摩擦模型与转子惯量
- 第3节: 经典辨识：线性回归与最小二乘
- 第4节: 持续激励与轨迹设计
- 第5节: 可微辨识完整Pipeline
- 第6节: 作业说明与本章小结
- 第7节: Project 2：四足机器人摩擦参数辨识

### 第4章: 强化学习与运动控制（上）

- 第1节: MDP形式化与策略梯度
- 第2节: 观测空间与动作空间
- 第3节: 奖励函数设计
- 第4节:  PPO算法与并行训练
- 第5节: 作业说明与本章小结
- 第6节: Project 3：四足机器人Trot步态训练

### 第5章: 强化学习与运动控制（下）

- 第1节: 域随机化与辨识引导的域随机化
- 第2节: 课程学习与地形生成
- 第3节: 教师-学生蒸馏
- 第4节: 多地形多扰动训练 Pipeline
- 第5节: 本章小结
- 第6节: Project 4：多地形+DR 下的 Trot 步态训练

### 第6章: Sim-to-Real 迁移

- 第1节: Sim-to-Real Gap 的三类来源
- 第2节: 摩擦前馈
- 第3节: Sim-to-Real 蒸馏与RMA
- 第4节: 基于递归最小二乘的在线辨识
- 第5节: 六层安全工程防护体系
- 第6节: 作业说明与本章小结
- 第7节: Project 5：策略部署与摩擦补偿

### 第7章: 感知导航与系统集成

- 第1节: 感知导航系统架构
- 第2节: 系统分层与模块职责
- 第3节: 能力边界与扩展方向
- 第4节: 本章小结
- 第5节: Project 6：MATRiX×RoamerX 自主导航

### 第8章: 实机部署与案例分析

- 第1节: IROS四足挑战赛冠军系统总览
- 第2节: 冠军方案核心算法
- 第3节: 四足到人形的技术迁移路线
- 第4节: 课程总结

## 对 wiki 的映射

| 课程主题 | wiki 页面 |
|---------|-----------|
| 课程总览 | [quadruped-control-curriculum](../../wiki/entities/quadruped-control-curriculum.md) |
| MATRiX 平台 | [matrix-simulation-platform](../../wiki/entities/matrix-simulation-platform.md) |
| RoamerX 导航 | [roamerx-navigation](../../wiki/entities/roamerx-navigation.md) |
| 可微仿真 | [differentiable-simulation](../../wiki/concepts/differentiable-simulation.md) |
| URDF | [urdf-robot-description](../../wiki/concepts/urdf-robot-description.md) |
| ABA / RNEA | [articulated-body-algorithms](../../wiki/formalizations/articulated-body-algorithms.md) |
| 关节摩擦模型 | [joint-friction-models](../../wiki/concepts/joint-friction-models.md) |
| 摩擦补偿 | [friction-compensation](../../wiki/concepts/friction-compensation.md) |
| PID | [pid-control](../../wiki/methods/pid-control.md) |
| MPC | [model-predictive-control](../../wiki/methods/model-predictive-control.md) |
| PPO | [ppo](../../wiki/methods/ppo.md) |
| 域随机化 | [domain-randomization](../../wiki/concepts/domain-randomization.md) |
| 课程学习 | [curriculum-learning](../../wiki/concepts/curriculum-learning.md) |
| 程序化地形 | [procedural-terrain-generation](../../wiki/concepts/procedural-terrain-generation.md) |
| Sim2Real | [sim2real](../../wiki/concepts/sim2real.md) |
| RMA / 蒸馏 | [privileged-training](../../wiki/concepts/privileged-training.md)、[paper-rma](../../wiki/entities/paper-rma-rapid-motor-adaptation.md) |
| 分层导航栈 | [hierarchical-quadruped-navigation-stack](../../wiki/concepts/hierarchical-quadruped-navigation-stack.md) |
| VLN | [vision-language-navigation](../../wiki/tasks/vision-language-navigation.md) |
| 步态 / Trot | [gait-generation](../../wiki/concepts/gait-generation.md) |
| 系统辨识 | [system-identification](../../wiki/concepts/system-identification.md) |
| 浮动基动力学 | [floating-base-dynamics](../../wiki/concepts/floating-base-dynamics.md) |
| 李群 / 四元数 | [lie-group-rigid-body-motions](../../wiki/formalizations/lie-group-rigid-body-motions.md) |

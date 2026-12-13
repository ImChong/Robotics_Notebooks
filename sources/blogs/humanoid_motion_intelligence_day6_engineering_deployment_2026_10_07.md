# 具身智能从入门到精通 Day 6：工程与实机部署

- **作者：** Yuanxq（具身智能研究室）
- **发表：** 2026-10-07
- **文章：** <https://mp.weixin.qq.com/s/Cb6Ykytada53ZLE4qbUb6g>
- **原项目：** <https://github.com/RealXiaoze/humanoid-motion-intelligence>
- **归档依据：** 用户提供的 27 页 PDF；仅整理索引，不转录原文。
- **核对范围：** 对照 27 页原刊打印版的标题、作者、日期、页序及首末正文。核对的是这篇公众号原文，不是系列 GitHub 首页或文中所引论文的全文。
- **通读：** 已完成
- **正文定位：** 第 1–3 页从传感时效和接触估计进入，列出接触辅助 InEKF 与操作空间控制；第 6–10 页串联控制、仿真差异和机器人平台；第 23–27 页收束到物理一致状态估计、迁移与工程记录。
- **独立文章节点：** [Day 6 导读](../../wiki/overview/humanoid-motion-intelligence-day6-engineering-deployment.md)

以下各项均链接至唯一详情节点；已有实体复用，不重复建页。

| 工作 | 独立详情 | 作用 |
|---|---|---|
| Contact-Aided Invariant Extended Kalman Filtering for Legged Robot State Estimation | [Contact-Aided Invariant Extended Kalman Filtering for Legged Robot State Estimation](../../wiki/entities/paper-notebook-contact-aided-invariant-ekf-for-legged-robots.md) | contact-aided state estimation |
| Operational Space Formulation | [Operational Space Formulation](../../wiki/entities/paper-operational-space-formulation.md) | unified robot motion and force control |
| Whole-Body Behaviors through Hierarchical Control of Behavioral Primitives | [Whole-Body Behaviors through Hierarchical Control of Behavioral Primitives](../../wiki/entities/paper-whole-body-behaviors-primitives.md) | hierarchical behavioral primitives |
| The Stack of Tasks | [The Stack of Tasks](../../wiki/entities/paper-hmi-stack-of-tasks.md) | prioritized inverse kinematics |
| Momentum Control with Hierarchical Inverse Dynamics | [Momentum Control with Hierarchical Inverse Dynamics](../../wiki/entities/paper-momentum-control-hierarchical-id.md) | humanoid momentum and inverse dynamics |
| Optimization-based Atlas Locomotion Planning and Control | [Optimization-based Atlas Locomotion Planning and Control](../../wiki/entities/paper-atlas-locomotion-optimization-stack.md) | Atlas planning, estimation and control |
| Crocoddyl | [Crocoddyl](../../wiki/entities/crocoddyl.md) | multi-contact optimal control framework |
| Berkeley Humanoid | [Berkeley Humanoid](../../wiki/entities/paper-notebook-berkeley-humanoid-a-research-platform-for-learni.md) | learning-based humanoid platform |
| ASAP | [ASAP](../../wiki/entities/paper-notebook-asap-aligning-simulation-and-real-world-physics.md) | sim-to-real physics alignment |
| ToddlerBot | [ToddlerBot](../../wiki/entities/paper-loco-manip-161-141-toddlerbot.md) | open-source learning-compatible humanoid |
| FiatLux | [FiatLux](../../wiki/entities/paper-fiatlux.md) | long-horizon humanoid benchmark |
| Bundled Contact Gradients | [Bundled Contact Gradients](../../wiki/entities/paper-bundled-contact-gradients.md) | stable gradients at contact events |
| Online Sim-to-Real Adaptation via Closed-Loop System Modeling | [Online Sim-to-Real Adaptation via Closed-Loop System Modeling](../../wiki/entities/paper-online-sim2real-closed-loop-modeling.md) | closed-loop online system modeling |
| CoPRE | [CoPRE](../../wiki/entities/paper-copre-proprioceptive-contact.md) | proprioceptive contact detection |
| TAPESIM | [TAPESIM](../../wiki/entities/paper-tapesim.md) | efficient adhesive-tape simulation |
| X2Real 论文 | [独立详情](../../wiki/entities/paper-x2real.md) | sim-to-real generalist-policy benchmark |
| X2Real 项目 | [独立详情](../../wiki/entities/x2real-project.md) | benchmark architecture, assets and reproducibility status |
| MotionForge | [MotionForge](../../wiki/entities/paper-motionforge.md) | dynamic-object task and data generation |
| The Cartesian Hand | [The Cartesian Hand](../../wiki/entities/paper-cartesian-hand-linear-fingers.md) | in-hand manipulation with linear fingers |
| H2RBench | [H2RBench](../../wiki/entities/paper-h2rbench.md) | human-to-robot transfer benchmark |
| PRIMO | [PRIMO](../../wiki/entities/paper-primo-human-motion-odometry.md) | human-motion prior for odometry |
| SmoothRL | [SmoothRL](../../wiki/entities/paper-smoothrl.md) | online RL during asynchronous execution |
| HumanoidVLN | [HumanoidVLN](../../wiki/entities/paper-humanoidvln.md) | physics-grounded humanoid navigation |
| EmbodiedGen V2 | [EmbodiedGen V2](../../wiki/entities/paper-embodiedgen-v2-sim-ready-world-engine.md) | simulation-ready 3D world generation |
| SIMPLE | [SIMPLE](../../wiki/entities/paper-loco-manip-161-075-simple.md) | simulation-based humanoid loco-manipulation |
| UniLab | [UniLab](../../wiki/entities/unilab.md) | heterogeneous asynchronous RL architecture |
| Safety-Critical Whole-Body Control | [Safety-Critical Whole-Body Control](../../wiki/entities/paper-motion-cerebellum-safewbc.md) | safe control barrier functions |
| PRIME | [PRIME](../../wiki/entities/prime-system-id.md) | physically consistent inertial and motion estimation |
| Humanoid Everyday | [Humanoid Everyday](../../wiki/entities/humanoid-everyday-dataset.md) | open-world manipulation dataset |
| Systematic Sim-to-Real Transfer for Diverse Legged Robots | [Systematic Sim-to-Real Transfer for Diverse Legged Robots](../../wiki/entities/paper-pace-sim2real-legged-robots.md) | hardware-aware legged sim-to-real |

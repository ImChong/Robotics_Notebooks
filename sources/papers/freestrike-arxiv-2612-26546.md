# FreeStrike: Learning Humanoid Badminton with Compatible Task Objectives

- **类型：** 论文 / arXiv 预印本
- **原文：** [arXiv:2612.26546v1](https://arxiv.org/abs/2612.26546v1) · [PDF](https://arxiv.org/pdf/2612.26546v1)
- **作者：** Bozhou Chen、Xingyun Wang（共同一作）、Rui Yang、Xingyang Gong、Yixin Zhu（共同通讯）、Wenxin Li（主要通讯）
- **机构：** 北京大学、加速进化（Booster Robotics），智能并行技术全国重点实验室、软硬件协同人工智能系统北京市重点实验室等
- **日期：** 2026-12-16；核对 2026-12-24
- **代码：** [BadmintonLab-Motion](https://github.com/ailab-pku/BadmintonLab-Motion)，[源码归档](../repos/badmintonlab-motion.md)
- **核对范围：** 16 页 PDF v1 全文，正文 I–VII、图 1–2、表 I–IV、式 1–8、致谢及参考文献，附录 A–K、图 H.1/K.1、各附录表；未逐篇重读第三方参考文献。公开代码另核对。
- **通读：** 已完成

## 摘录与判读

- §III：平衡、触球与出球效果的可行 rollout 集求交集。保留多个可行下级解，再用奖励资格门控阻止违反前置条件的上级奖励；不等于控制器串联或课程阶段，不构成形式安全保证。
- §IV / D：默认 receive 高度 0.55 m 饱和，roll/pitch ±45° 全分至 90° 零分。事件支付时检查根高 ≥0.50 m、各角绝对值 ≤45°。下降高度 [0.30,1.30] m 窗口无水平过滤，200 Hz 子步记录最小甜区距离；一次性接近分 exp(-max(d*-0.10 m,0)/1 m)，未触球但有合格样本也可得分。滤波拍—球力首次 >1 N 且碰前高度合格未落地锁存，碰前局部 x 符号判拍面。正确拍面与身体门控才有触球分；下一控制步出球分再次检查身体门控，速度在 5 m/s 饱和，方位 ±30° 全分至 ±90° 零分、仰角 [0°,40°] 全分至 -50°/90° 零分。接近/触球/出球权重 3/1/5；后续恢复和整次平衡另计，发奖之后仍可能摔倒。
- §V / A–C：固定球拍 100 g、665 mm；刚体碰撞近似，恢复系数 0.75 为设定而非识别结果。球 m=0.00519 kg，球形代理半径 25 mm，仿真施加重力、二次阻力 k=0.00110 kg/m，出球由 PhysX 接触而非改速度脚本。默认任务 10% 静止/10% 手持/10% 横越/70% 来球（只正手）；左中右 bank 各 20,000 条，shooting 目标点和时刻仅定义喂球，不是策略命令。59 条验证轨迹全轨迹拟合初速，重力模型 RMSE 中位 37.12 cm、二次阻力 3.19 cm，非在线预测精度。
- D–G：4096 环境，物理 5 ms、策略 50 Hz，rollout 24 步，actor/critic 均为 512/256/128 ELU，PPO clip 0.2、γ=0.995、GAE 0.95、lr=1e-3、5 epoch、16 minibatches；参考 AMP-PPO 固定探索 std 0.25、save 1000、50k cap。FBX→BVH→Bip01 keypoint morphing→Pinocchio 五帧 IK；0.65 尺寸缩放，6 mm 骨长容差，地面约束不确保无自碰或动力学可行。T1 AMP 4×52=208，std floor 0.05，16 rollout 更新。域随机化含摩擦、质量、COM、默认关节角和 reset 状态。
- H–J：94 维 actor/critic：yaw 1、court root−(0,0,0.7) 3、五帧球坐标 15、body gyro 3、gravity 3、相对关节角/速度各 23、上一 raw action 23。50 Hz→23 关节目标；入口 ready 策略为单独权重、跟随末姿态 5 s 再切 striking actor/normalizer。ROS2 外部动捕与 LowState 分锁异步，只球查询对时，VRPN receipt stamp 非曝光时间。≤20 ms 保持，长龄用锚定线性阻力曲线/重力/阻尼/静止 fallback，350 ms 封顶；53,217 条查询日志均零 lead。躯干 pose 暂停时保持最近值，无 age limit。
- §VI-A 表 I：早期 court-return 评估五个独立策略。task-only 高远/吊/挑 hit 99.92/99.97/99.80%，return 99.85/91.81/89.08%，target 79.88/82.23/64.65%；clear 122,880 次中 99.84% 同时触球且无摔倒/过倾终止。AMP clear 同项 99.91%、target 82.48%，AMP lift target 56.24%、return 96.86%。192 成对 clear 喂球 AMP 185/192 hit vs task-only 191/192，最近参考距离 0.955 vs 1.305；feed 与身体正则也不同，不能单独归因 AMP。
- §VI-C/K：单记录 80.06 s 遮挡 replay 与 25 sessions/84 feeds 独立成对位置重建 replay 不同。后者 100 ms gap（实际 age 中位 110 ms）tracker 5.59 cm vs 恒速 12.43 cm，69/84 改善；按 session bootstrap 中位差 7.38 cm（95% 6.44–8.73）；300 ms gap 长尾 tracker P95 1.92 m vs 恒速 1.74 m；同一动捕参考，不能推出绝对定位或闭环提升。
- §VI-D 表 IV：真机 T1 单策略，27 sessions 84 条离线识别喂球，54/84 满足 3–35 m/s 且水平偏角 ≤45°；严格 5–35 m/s 且 ≤30° 为 48/84。54 条的中位速度 12.48 m/s，50 条观测到出球穿 x=0、32 条高过模型网高；非场内落点、连续多拍或无摔倒指标。
- §VII：固定击球点 baseline、拍面/身体门控独立及组合消融都尚计划；真机逐球联合评估平衡、触球、出球、过网与落点待补。

## 对 wiki 的映射

- [FreeStrike](../../wiki/entities/paper-freestrike.md)

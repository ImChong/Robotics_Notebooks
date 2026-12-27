# QuadArm-VLA: Shaping Vision-Language-Action Systems for General Quadrupedal Whole-Body Loco-Manipulation

- **论文：** [arXiv:2611.40244v1](https://arxiv.org/abs/2611.40244v1) · [PDF](https://arxiv.org/pdf/2611.40244v1)
- **发布日期：** 2026-11-30，技术报告。
- **作者：** Zhiming Xu、Xu Li（共同一作）、Yi Zou、Lei Zhao、Jiawei He（项目负责人）。
- **机构：** 卡内基梅隆大学、北京邮电大学、XYZ Embodied AI、北京智源人工智能研究院。
- **项目页：** https://quadarm-vla.github.io/
- **核对范围：** v1 PDF 20 页，正文 §1–5、参考文献及附录 A–F（任务评分、失败分析、UMI-on-Legs、WBC 训练、遥操作、VLA 数据/部署）；项目站点 HTTP 200，全部可见文字、交互说明和链接读过，未观看全部视频或复现实验。
- **通读：** 已完成
- **源码状态：** 原文承诺开源；截至 2026-12-27 项目页无官方训练/部署仓库或权重链接，额外检索未发现匹配公开实现；不把引用的其他项目当作 QuadArm-VLA 源码。详见 [项目页归档](../sites/quadarm-vla.md)。

## 方法与接口

Go2 的 12 腿关节与 ARX X5 的 6 臂关节缺乏可直接重定向的人体同构运动。先用 PPO 学统一 πwbc，全18关节输出，输入平面速度/偏航率3D和世界系末端位姿（位置+旋转），同时采样移动与操作命令、分开两路价值估计、可达目标采样。碰撞拒绝阈值1N，Sobol离线采样77,777姿态，扰动3.7cm/7°，另有需腿部协助的低/高目标。遥操作员用PICO手柄以clutch指定相对末端位姿、摇杆指定base速度、trigger指定夹爪；LiDAR惯性里程计提供世界位姿，记录命令和实际实现。人能补偿统一控制器残余误差和延迟，不意味开环VLA可以补偿。

冻结 πwbc，以4,096 env、50Hz、20s episode、共72,000步/env rollout，去除15,632失败（5.2%）保留284,286完整episode；记录臂关节、臂安装座roll/pitch和base命令，按阶段对8通道做零相位二阶Butterworth滤波（截止0.11–0.75Hz，只能用于离线参考生成，不是实时低通）。再用 PPO 训练 πdwbc 追踪完整参考轨迹，而不只学终点。臂6D由关节PD，腿12D由 πdwbc（输入所实现臂关节等）跟踪臂安装座roll/pitch和3D base速度。两次PPO均4096 env、72k步/env、3000更新、24步rollout、5 epoch、4 minibatch、history5，种子42；前者18动作/2 critic，后者12动作/1 critic。共享3Hz trot参考。每阶段约2.949亿 env steps，不等于实际训练时间。

π0.5输入双RGB（前置D435、腕D405）+语言+13D状态（安装座roll/pitch/episode相对yaw3、臂6、夹爪1、上一base命令3），无需直接读腿关节作高层输入，上一base速度命令是实际速度的替代。输出12D（6臂目标、2安装座姿态、1夹爪、3base命令），另一比较接口10D（相对chunk起点末端位置3、旋转向量3、夹爪1、base3）。以遥操作实际臂/姿态/夹爪与命令base混合标签。π0.5 chunk H=50，GR00T N1.7 H=40，作者按50Hz标为1s/0.8s；附录同时称相机30Hz、以腕相机timeline建立样本，未明确重采样的实现，复现时要对齐真实时间戳，勿简单把30Hz样本当50Hz动作。训练时TTRTC采样 d∈[0,10]整数，已承诺前缀无噪且不计loss，其余flow matching，部署提供旧chunk和已执行数量；5积分步RTX4090 π0.5 100ms、GR00T83ms（推理延迟非控制频率）。π0.5全参VLM+action expert微调；GR00T冻结语言/视觉，训练projector/DiT/VLLN；1–99分位归一化、BF16。多任务2200示范26k步、batch128；单任务400/500示范9k/12k，midtraining 900示范15k。10%滤除，含同步误差(0.05s image-state/0.10s前腕)、静止、尖峰；ROS2记录50Hz，VR命令30Hz，双RGB30Hz，Orin低层控制50Hz，SDK arm/leg loops 500Hz。

## 评测与局限（作者报告）

- 表1：可达命令 πwbc末端位置0.059m/方向0.265rad vs RoboDuet 0.198m/1.371rad（相对降低70.2%/80.7%；叙述70.4%为未舍入值口径）；OOD 0.185/0.744 vs0.264/1.231。去联合训练/双critic误差明显增加。均为仿真，单独调奖励并报告最佳观察分数，未宣称多种子显著性。
- 表2：平地 πdwbc ERW0.811 m³ vs0.665、位置0.031 vs0.047m、姿态0.121 vs0.194rad；ERW是达成3cm及5°误差阈值目标凸包体积（+22%），不是几何极限改变。无插值/SLERP仿真位置误差0.033/0.031m接近，但真机无插值严重振荡5项均零进度，SLERP不稳定姿势；两失败模式在10个独立试验中持续。完整rollout包含姿态转移的动力学先验，模拟稳态跟踪误差不能代替真机任务验证。
- 5项真机各10次，进度 = 依序完成的阶段数/总阶段数（3、4、5、3、6），可部分得分，不能当成功率。多任务进度分别100/85/80/100/90%，等权均值91%，强光/背景68%，物体/布局变化62%；图像亮度等增强后56%。抽屉把手、顺序记忆、擦拭残留和推箱接触失败具体见附录B。
- 图4单任务消融：去TTRTC，pick/place 90→33%，drawer78→0%；加入腿关节或移除roll/pitch的drawer 72/66%与基线78%差异落于误差条，非决定性。结构化接口使drawer π0.5 40→78、GR00T 0→62%；基础差异可能来自动作错配，不当成通用 backbone 排名。附录C对 UMI-on-Legs 训练于 stationary 示范，低延迟仿真误差1.01cm/1.84°，25Hz LiDAR 90–120ms延迟匹配后3.22cm/4.66°，真实鼻仰姿态使前视相机偏离，所有评测任务未完成，正则未按任务调优。
- 直接从π0.5微调：transport 200示范100% progress，pushing 50/100无进度、400达90%；midtrain其他任务900示范后transport 50条从50到80%且100条达100%，pushing100条达65%，低数据有效而非提升最终上限。依赖本体数据，未验证跨四足变体；无正式完整代码、模型/数据或独立复跑。

## 对 wiki 的映射

- [QuadArm-VLA](../../wiki/entities/paper-quadarm-vla.md)

# FlashNeRD: Performance-First Contact-Rich Neural Robot Dynamics

- **原文：** [arXiv:2610.09130v1](https://arxiv.org/abs/2610.09130v1) · [PDF](https://arxiv.org/pdf/2610.09130v1) · [HTML](https://arxiv.org/html/2610.09130v1)，2026-10-06。
- **作者：** Mohammadmehdi Ataei、Mohammad Amin Nabian、Jie Xu、Miles Macklin、Yashraj Narang、Eric Heiden、Octi Zhang、Yunrong Guo、Ruben D’Sa、Oliver Hennigh、Gavriel State、Sanjay Choudhry。
- **机构：** NVIDIA。
- **代码：** https://github.com/newton-physics/newton-neural
- **核对范围：** PDF 9 页文字抽取，§I–VI、公式 1–7、表 I–II、图 1–8 图注、参考文献；无独立附录，未逐像素核验图像；结合 HTML 与固定版本公开实现。
- **通读：** 已完成
- **映射：** [FlashNeRD](../../wiki/entities/paper-flashnerd.md)

## 原文核读

1. 训练状态含关节位置/速度，浮动基座另含姿态、线速度、角速度；状态、重力方向、控制量及接触描述转入机器人坐标系，预测一步增量，姿态按旋转复合。训练来自随机初态与控制而非专家策略；标准化增量 MSE 并遮蔽无效转移。
2. 四层并行注意力与 SwiGLU，合并 QKV/gate/up 输入及输出投影，单共享 KV head、相对 lag bias、直接仿射 readout；每步仅编码最新帧。各层历史 span 有界，感受野 R=1+Σ(S−1)。固定缓存不随 rollout 长度增长；环境 reset 独立清历史。Contact set 为行嵌入、掩码加权池化、多槽及归一化 log count，当前碰撞几何仍由解析引擎计算。
3. 表 I（GB200、模型计算，不含物理/环境）：512000 batch CartPole 67.7/1.22、Franka 25.0/0.981、G1 24.8/0.976 百万 transitions/s（Flash/Optimized NeRD）；约 55.5/25.5/25.4 倍。16 batch 约 2 倍。200 步 prefix NRMSE 分别 0.0599/0.106、0.674/0.747、0.302/0.319。CartPole 与 Franka 数据来自 SolverFeatherstone，G1 来自 MJWarp；相同数据/划分/控制/十帧历史，2048 条评估轨迹，时延取 9 个稳态 replay 组中位数。
4. ANYmal-C：单 GB200、16384 环境、300 PPO iterations、24 transitions/env/iteration，每方法一训练 seed。首次过 MJWarp 最后 20 次平均回报的 95% 阈值为 Flash 34.3 s、Optimized NeRD 93.2 s、MJWarp 129.9 s、NeRD 357.5 s；完整 300 次为 79.1/204.9/255.9/657.5 s。排除采数、动力学训练、初始化。最终在 MJWarp 256 环境×1000 步 mean actions，训练奖励分别 28.0/27.6/27.8/27.0。Microduck 100 次 PPO 迭代平均 212 vs 312 s（2 seeds）。不能把 34 s 说成完整训练，也不能与 12 月发布的 65536 环境吞吐直接对比。
5. DIAL-MPC：160 候选动作序列×24 步，六种平台，所有执行均在 Newton MJWarp；Flash/MJWarp/固定探针 NeRD 6/6、6/6、1/6，单次决策中位数 1720/3528/2441 ms，超过 20 ms 控制周期，离线或慢时钟。两模型同时变化架构与接触编码，不是独立消融。
6. Allegro：4.19M 随机状态命令样本，无目标物体的预约束自由运动监督，240 Hz 物理、30 Hz 策略。双向模型自由增量除以物理步长后由 MJWarp 共同求解触碰及关节约束，不能把接触效应重复叠加。单训练 seed、5501 次更新，独立 MJWarp 512 episode 测试中双向/解析/单向平均达成目标 14.26/14.49/1.79，掉落率 9.0%/8.2%/18.9%；双向相对解析约低 1.6%。并不等于任意操控成功率。
7. 固定机器人、执行器与时间步；有限历史、接触容量及浮动基座混合求解限制。论文时间使用 GB200；未验证小显卡或机载设备。论文提及早期 NeRD 真机迁移，不是本篇 FlashNeRD 真机成绩。

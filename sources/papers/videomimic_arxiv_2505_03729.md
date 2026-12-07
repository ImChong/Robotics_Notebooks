# VideoMimic: Visual Imitation Enables Contextual Humanoid Control（arXiv:2505.03729）

> 来源归档（ingest · 全文通读）

- **标题：** Visual Imitation Enables Contextual Humanoid Control
- **短名：** VideoMimic
- **类型：** paper / humanoid / real-to-sim-to-real / motion-retargeting / contextual-control
- **会议：** CoRL 2025（Best Student Paper Award，PMLR v305）
- **arXiv abs：** <https://arxiv.org/abs/2505.03729>
- **PDF：** <https://arxiv.org/pdf/2505.03729>
- **Proceedings：** <https://proceedings.mlr.press/v305/allshire25a.html>
- **项目页：** <https://videomimic.github.io/> / <https://www.videomimic.net/>
- **代码：** <https://github.com/hongsukchoi/VideoMimic>（归档见 [`sources/repos/videomimic.md`](../repos/videomimic.md)）
- **作者：** Arthur Allshire*、Hongsuk Choi*、Junyi Zhang*、David McAllister*、Anthony Zhang、Chung Min Kim、Trevor Darrell、Pieter Abbeel、Jitendra Malik、Angjoo Kanazawa（* 共同一作）
- **机构：** 加州大学伯克利分校（UC Berkeley）
- **硬件：** Unitree G1（23-DoF 实机部署，机载 Jetson Orin NX @ 50 Hz + Fast-LIO2 高程图）
- **入库日期：** 2026-12-07
- **核对范围：** 通读 `arXiv:2505.03729v5`（2025-08-29）PDF 全文（22 页、1616 行抽取文本）：摘要、§1 引言、§2 相关工作（Table 1）、§3 Real-to-Sim 数据获取、§4 策略学习四阶段管线、§5 实验（SLOPER4D 重建基准 Table 2、123 段视频数据集、MPT 消融 Fig. 6、Unitree G1 真机测试 Fig. 5）、§6 结论、§7 局限，以及附录 A（A.1–A.5 联合优化公式、GeoCalib 重力对齐、NKSR 网格化、PyRoKi 重定向、SLOPER4D 评测细节与 ego-view RGB-D 渲染）、附录 B（B.1–B.8 PPO 超参、Actor/Critic 观测表 Table 3、动作边界损失、IsaacGym 跨环境地形碰撞规避、奖励表 Table 4、阶段终止阈值、域随机化 Table 5、123 段视频分布 Table 6）、附录 C（真机 C++ 部署 PD 增益与渐进验证）。
- **通读：** 已完成
- **一句话说明：** 从单目手机 RGB 视频联合重建度量尺度 4D 人体运动与场景几何，经 PyRoKi 重定向到 Unitree G1，再通过「MoCap 预训练 → 地形条件跟踪 → DAgger 蒸馏 → 欠条件 RL 微调」四阶段训练出仅凭本体感知、11×11 局部高程图与根方向即可在未知真机环境爬楼梯、坐椅、起立的单一情境感知全身控制策略。

---

## 摘要级要点

- **核心问题（contextual control）：** 传统奖励工程 RL 需要为每种地形/动作手工调参；传统模仿学习（DeepMimic、H2O、ExBody2、ASAP）大多假设平地或依赖 MoCap/预设场景。如何直接从日常单目 RGB 视频同时获得人体动作与周围物理环境，并让单一策略根据当前地形上下文自动选择踏步、上下楼梯、坐下/站起等行为？
- **Real-to-Sim 联合重建（§3 & 附录 A）：**
  1. **预处理（§3.1）：** Grounded SAM2 分割追踪人物，VIMO 回归逐帧 SMPL 局部姿态 $\theta_t$ 与体型 $\beta$，ViTPose 提取 2D 关键点，BSTRO 预测足部接触标签；MegaSaM（纹理丰富场景）或 MonST3R（无纹理场景）输出每帧深度 $D_t$、相机位姿 $[R_t|t_t]$ 与内参 $K$。
  2. **联合人类–场景尺度对齐（§3.2，MegaHunter）：** 鉴于单目视觉 SLAM 尺度模糊，以 SMPL 人体身高先验为度量锚点，在 JAX Levenberg–Marquardt 求解器中联合优化全局平移 $\gamma^{1:T}$、朝向 $\phi^{1:T}$、局部姿态 $\theta^{1:T}$ 与场景点云缩放系数 $\alpha$（目标含 3D 关节 L1、2D 重投影误差与时间平滑正则）；A100 编译后 300 帧约 20 ms。可选按 G1 体型预拟合 SMPL $\beta^\star$ 缩放场景（真机部署阶段关闭以保留真实尺度）。
  3. **仿真就绪资产与重定向（§3.3 & A.3）：** GeoCalib 估计重力方向对齐 $+z$；点云去噪、围绕人体 $\pm 2\text{ m}$ 裁剪与 $0.1\text{ m}$ 体素下采样（保留约 5% 点数）后，用 NKSR 生成粗糙网格，再通过自顶向下光线投射插值补洞并二次 NKSR 网格化（300 帧约 60 s）。最后用 PyRoKi（JAX L-M）在胶囊体近似碰撞与高度图约束下求解 G1 关节角 $q^{1:T}$、根位姿、连杆缩放及足部防滑/防碰撞代价（300 帧 A100 约 10 s）。
- **四阶段策略学习（§4 & 附录 B）：**
  1. **Stage 1 · MoCap Pre-Training (MPT)：** 在 LAFAN 重定向 MoCap 数据上用 DeepMimic PPO 预训练（无高度图输入），稳定平衡并跨越人形-人体形态差异。
  2. **Stage 2 · Scene-Conditioned Tracking：** 加载 MPT 权重，以初始权重 0 残差投影引入 $11\times 11$ 局部高程图，在 123 段单目视频重建的真实地形网格上训练多任务全身轨迹跟踪（含 MoCap 10% 混训与难动作上采样）。
  3. **Stage 3 · Distillation (DAgger)：** 去掉未来/目标关节角与根 roll/pitch 特权条件，仅保留本体感知历史（5 步）、$11\times 11$ 高程图与相对目标位置/偏航角，蒸馏出兼容手柄或高层规划器指令的通用学生策略。
  4. **Stage 4 · Under-conditioned RL Finetuning：** 在去除了参考关节角条件的观测下继续用 PPO 微调（低学习率 $2\times 10^{-5}$，放宽终止误差阈值至 $1.2\text{ m}$），促使策略针对局部地形自发形成恢复步态与鲁棒上下梯/坐起动作，并能利用质量较低的参考视频作为「数据驱动奖励信号」。
- **主要结果（§5）：**
  - **SLOPER4D 重建对比（Table 2）：** 轨迹误差 WA-MPJPE $112.13\text{ mm}$、W-MPJPE $696.62\text{ mm}$（对比 WHAM $189.29/1148.49$、TRAM $149.48/954.90$），场景 Chamfer 距离 $0.75\text{ m}$（对比 TRAM $10.66\text{ m}$）。
  - **MPT 消融（Fig. 6）：** 去掉 MoCap 预训练后在带噪视频参考上几乎无法学会有效站立与跟踪（30k iter 内成功率显著落后）。
  - **Unitree G1 实机（§5.2 & 附录 C）：** 在 23-DoF G1 机载 Jetson Orin NX 以 50 Hz 运行，由 Fast-LIO2 + 概率地形建图提供 360° 高程图，单一策略无需任务切换即完成室内外多款楼梯上下、椅子/长椅坐下起立、斜坡与碎石草地穿越，并在楼梯打滑时出现单腿跳恢复行为。

---

## 核心实验与参数摘录

### 1) 自采 123 段手机视频分布（Table 6）

| 类别 | 片段数 | 典型内容 |
|------|--------|----------|
| Climbing up stairs | 39 | 上楼梯、倒走上梯、上台阶/方块 |
| Climbing down stairs | 36 | 下楼梯、倒走/侧身下梯 |
| Both up & down stairs | 13 | 连续上下梯、双人反向场景 |
| Standing (only) | 7 | 从坐姿起身 |
| Sitting (only) | 12 | 坐沙发/椅子/长椅 |
| Both sitting & standing | 5 | 连续坐下再站起 |
| Terrain traversing | 11 | 梅花桩/垫脚椅、人行道、踩木板 |
| **合计** | **123** | 另有 10 段 LAFAN 平地行走（采样比例约 90% 视频 + 10% LAFAN） |

### 2) 策略网络与训练关键超参（附录 B）

- **仿真器与算力：** IsaacGym @ 200 Hz，control decimation 4（策略 50 Hz，$\Delta t = 0.02\text{ s}$），最大反穿透速度压低至 $0.1\text{ m/s}$ 防参考穿透弹飞；2× RTX 4090（每卡 4096 环境，合计 8192 并行环境）。作者指出 IsaacGym 存在不同逻辑环境若共享世界坐标空间会触发跨环境碰撞的 bug，单片段训练时需复制并空间分散地形。
- **PPO 与网络：** 4 层 MLP `[1024, 512, 256, 128]`；$\gamma=0.99$，$\lambda=0.95$，KL 目标 0.02（自适应倍数 1.2），从头训练 $lr=10^{-3}$，微调 $lr=2\times 10^{-5}$，动作限幅 $\epsilon=8.0$ 并附边界损失（系数 $5\times 10^{-4}$）。
- **观测（Table 3）：** 本体历史 5 步（角速度 3D、投影重力 3D、关节位置 $n_{\text{dof}}=23$、关节速度 23D、上步动作 23D）+ 5 步相对目标 $xy$/yaw；Stage 1–2 额外输入当前帧目标关节角/根 roll & pitch；Stage 2–4 输入躯干周围 $11\times 11$（间距 $0.1\text{ m}$，共 121D）高程图；Critic 额外访问线速度、连杆高度/位置/速度、足部接触标志。
- **终止阈值递进（B.6）：** Stage 1 MPT $0.3\text{ m}$ → Stage 2 地形跟踪 $0.5\text{ m}$ → Stage 4 微调 $1.2\text{ m}$（刻意放宽以允许偏离参考的恢复步态）。
- **真机部署 PD 增益（附录 C）：** 非踝关节 $K_p=75, K_d=2$；踝关节 $K_p=20$，$K_d=0.1$（roll）/ $0.2$（pitch），低刚度避免上下梯与坐椅重接触冲击。

---

## 论文自述局限（§7）

1. **单目 4D 重建脆性：** MegaSaM 在低纹理区域易出现相机漂移与重影层，且无法精细分离动态人体点导致人体点误融进背景或双脚埋入地面；NKSR 去噪时可能过度平滑楼梯窄踏步边缘或产生尖刺伪影（缺失关键几何的片段需人工剔除）。
2. **重定向局部极小值：** PyRoKi 为软惩罚/非线性局部优化，在复杂场景中「足部接触匹配」与「碰撞规避」冲突时易落入次优解，依赖下游 RL 兜底清理。
3. **感知与表征分辨率受限：** 推理期仅依赖 $11\times 11$ 粗高程图与本体感知，无法感知悬空障碍物，也不足以支持精细手部/物体操作；仿真假设场景为单一刚体网格，尚未扩展至铰接或可形变物体。
4. **数据规模与动作平滑度：** 蒸馏策略仅训练于 123 段片段，偶发依赖恢复步态导致动作略显生硬。

---

## 对 wiki 的映射

- 实体页：[`wiki/entities/videomimic.md`](../../wiki/entities/videomimic.md)
- 代码归档：[`sources/repos/videomimic.md`](../repos/videomimic.md)
- 相关方向：[`wiki/concepts/motion-retargeting.md`](../../wiki/concepts/motion-retargeting.md)、[`wiki/methods/crisp-real2sim.md`](../../wiki/methods/crisp-real2sim.md)、[`wiki/entities/paper-hrl-stack-03-omniretarget.md`](../../wiki/entities/paper-hrl-stack-03-omniretarget.md)、[`wiki/entities/paper-zest.md`](../../wiki/entities/paper-zest.md)

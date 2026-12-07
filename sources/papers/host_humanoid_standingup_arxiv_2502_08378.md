# Learning Humanoid Standing-up Control across Diverse Postures（arXiv:2502.08378）

> 来源归档（ingest）

- **标题：** Learning Humanoid Standing-up Control across Diverse Postures
- **简称：** HoST（Humanoid Standing-up Control）
- **类型：** paper / humanoid / whole-body RL / sim2real / fall recovery
- **arXiv abs：** <https://arxiv.org/abs/2502.08378>
- **arXiv HTML：** <https://arxiv.org/html/2502.08378>
- **PDF：** <https://arxiv.org/pdf/2502.08378>
- **版本：** arXiv:2502.08378v2（2025-04-19，RSS 2025 Best Systems Paper Finalist）
- **项目页：** <https://taohuang13.github.io/humanoid-standingup.github.io/>
- **代码：** <https://github.com/InternRobotics/HoST>（README 与论文亦引用 <https://github.com/OpenRobotLab/HoST>，同一实现）
- **视频：** [YouTube](https://www.youtube.com/watch?v=Yruh-3CFwE4) · [Bilibili](https://www.bilibili.com/video/BV1o2KPeUEob/)
- **机构：** 上海人工智能实验室（Shanghai AI Laboratory）；上海交通大学（SJTU）；香港大学（HKU）；浙江大学（ZJU）；香港中文大学（CUHK）
- **会议：** RSS 2025（**Best Systems Paper Finalist**）
- **硬件：** Unitree G1（23-DoF，35 kg / 1.32 m，Jetson Orin NX，真机直接部署）；扩展验证 Unitree H1（19 DoF）/ H1-2（27 DoF）、High Torque Mini Pi、DroidUp（部分代码陆续发布）
- **入库日期：** 2026-06-05
- **核对范围：** 通读 arXiv:2502.08378v2 PDF 全文（§I 引言–§VIII 局限与未来方向、参考文献、Appendix A–B、Table I–VI、Fig. 1–13 图注），并核对项目页（humanoid-standingup.github.io）及仓库 InternRobotics/HoST@70bb580（README 与核心环境/配置源码）。
- **通读：** 已完成
- **一句话说明：** 无预定义轨迹、从零 PPO 学习人形**多姿态起身**；**多 critic + 四地形课程 + 竖直拉力探索 + L2C2 平滑与动作 rescaler 约束**，Isaac Gym 训练后 **G1 真机零额外 sim2real 微调** 部署。

## 摘要级要点

- **问题：** 起身控制是人形跌倒恢复与「坐/躺→站立」场景的基础能力；既有方法多限于仿真、依赖地面特定参考轨迹，或无法在沙发/斜坡/户外等多姿态真机泛化。
- **方法（HoST）：** 将起身建模为 MDP，**本体感知状态**（IMU 角速度/roll/pitch、关节位速、上步动作、动作缩放系数 $\beta$）+ **5 帧历史**；动作为关节位置增量经 PD 力矩执行；**四组奖励**（task / style / regu / post）按三阶段（扶正→跪姿→站起）激活；**多 critic PPO** 对各奖励组独立估计 return 再加权 advantage。
- **探索：** 训练早期对基座施加**竖直拉力课程** $\mathcal{F}$（躯干近竖直后生效，随 episode 末高度目标递减），类比婴儿扶起辅助。
- **真机约束：** **动作 rescaler** $\beta$ 课程收紧输出界以抑制暴力冲撞；**L2C2** 平滑正则抑制振荡。
- **Sim2Real：** **四仿真地形**（ground / platform / wall / slope）覆盖多样初始姿态 + **域随机化**（质量、CoM、摩擦、PD 增益、力矩 RFI、控制延迟等）；**4096** 并行环境，Isaac Gym + rsl_rl PPO。
- **评测指标（仿真协议）：** $E_{\mathrm{succ}}$、$E_{\mathrm{feet}}$（脚移动距离）、$E_{\mathrm{smth}}$、$E_{\mathrm{engy}}$；真机展示抗外力、绊脚物、**12 kg** 载荷、极端初始姿态等。

## 与相关路线的对比（论文 Table I 归纳）

| 能力维度 | 典型轨迹跟踪 RL | 地面参考 + RL | 从零 RL（仿真） | 真机 + 无参考 | 超地面姿态 | 高 DoF | 单阶段训练 |
|----------|----------------|---------------|-----------------|---------------|------------|--------|------------|
| HoST | — | — | — | ✓ | ✓ | ✓ | ✓ |

与 [SD-AMP](../../wiki/entities/paper-unified-walk-run-recovery-sdamp.md) 的差异：**SD-AMP** 用 **AMP 运动先验 + 重力门控双判别器** 在**行走/跑/跌倒起身**间统一；**HoST** 专注**纯起身技能**、**无 MoCap 参考**、强调**非地面初始姿态**（墙/台/坡）与**系统级真机约束**（平滑/速度界），RSS 2025 系统论文 finalist。

## 核心摘录（面向 wiki 编译）

### 三阶段与奖励分组（§IV-B, Table VI, Appendix B）

1. **扶正（righting，$h_{\mathrm{base}} < H_{\mathrm{stage1}} = 0.45\text{ m}$）** → 2. **起身/跪升（rising，$H_{\mathrm{stage1}} < h_{\mathrm{base}} < H_{\mathrm{stage2}} = 0.65\text{ m}$）** → 3. **站立保持（standing，$h_{\mathrm{base}} > H_{\mathrm{stage2}}$）**；各阶段激活对应奖励子集。
- 四组奖励与权重（Table VI）：$w_{\mathrm{task}} = 2.5$（头部高度 `ftol`、基座竖直朝向）、$w_{\mathrm{style}} = 1$（腰/髋/膝/肩角度偏离、支撑面落足、踝平行关键点、足距、防绊脚、小腿垂直地面、起身角速度）、$w_{\mathrm{regu}} = 0.1$（关节加速度/速度/力矩/功率、动作变化率与平滑、PD 跟踪误差、关节软限位）、$w_{\mathrm{post}} = 1$（站稳后角/线速度、基座垂直、目标高度 $h_{\mathrm{base}}^{\mathrm{target}}$、上身目标姿态、双脚高度平行）。
- 多 critic（MuC）：4 个独立 critic $V_{\phi_i}$ 分别估计各组 return 并独立做 GAE 与组内均值-方差归一化，再按权重加权聚合优势函数 $A$ 更新 PPO。

### 探索与运动约束课程（§IV-C–D, Appendix B）

- **竖直拉力课程 $F$：** 初始施加 $200\text{ N}$ 向上基座拉力（仅在躯干近竖直后生效，源码 `projected_gravity[:, 2] < -0.8`）；当 episode 末头部高度 $h_{\mathrm{head}}$ 达目标 $H_{\mathrm{head}}$ 时每次递减 $20\text{ N}$，下限 $0\text{ N}$。
- **动作 rescaler $\beta$：** 初始 $\beta = 1$，按同条件每次递减 $0.02$，下限 $0.25$（README 提示真机可微调至 $0.3$ 以进一步抑制抖动）。
- **L2C2 平滑正则：** 在相邻状态插值点 $\bar{s}_t = s_t + (s_{t+1}-s_t)\cdot u$ 上同时约束 actor 与各 critic 输出距离，$\lambda_\pi = 1, \lambda_V = 0.1$。

### 观测、动作、地形与训练超参（§III, §IV-E–F, Table II, Appendix A–B）

- 状态 $s_t=[\omega_t, r_t, q_t, p_t, \dot{p}_t, a_{t-1}, \beta]$（5 帧历史）；策略 50 Hz（每 episode 500 步 / 10 s），仿真 PD 200 Hz、真机 PD 500 Hz。
- PD 目标 $p_t^d = p_t + \beta a_t$，$a_t\in[-1,1]^{|A|}$。Actor 为 `[512, 256, 128]` 3 层 MLP，每个 Critic 为 `[512, 256]` 2 层 MLP；PPO 每迭代 50 步/环境、5 个 epoch、4 个 mini-batch，$\gamma = 0.99$，$\epsilon = 0.2$，熵系数 $0.01$。
- 四地形参数（Appendix B）：Ground（平地）、Platform（高度 $20\text{–}92\text{ cm}$）、Slope（倾角 $1^\circ\text{–}14^\circ$）、Wall（倾角 $14^\circ\text{–}84^\circ$）。
- 域随机化（Table II）：躯干质量 $U(-2, 5)\text{ kg}$、CoM 偏移（XY $\pm 0.12\text{ m}$ / Z $\pm 0.08\text{ m}$；注：G1 默认配置代码内另设 `com_displacement_range=[-0.03, 0.03]`）、连杆质量 $0.8\text{–}1.2\times$、摩擦 $0.1\text{–}1$、恢复系数 $0\text{–}1$、PD 增益 $0.85\text{–}1.15\times$、力矩 RFI $\pm 0.05\times\tau_{\lim}$、电机强度 $0.9\text{–}1.1\times$、控制延迟 $0\text{–}100\text{ ms}$、初始关节扰动。

### 仿真评测与消融（§V, Table III, Appendix A）

- 评测协议：每地形 5 组 × 250 episodes（共 1250 episodes），达标高度 $h_{\mathrm{targ}}$ 坡地为 $0.6\text{ m}$、其余地形为 $0.7\text{ m}$。
- HoST 仿真成功率 $E_{\mathrm{succ}}$：Ground **99.5%**、Platform **99.8%**、Wall **94.2%**、Slope **98.5%**（History-5 组表报 **98.6%**）。
- **无多 critic（w/o MuC）：** 四地形成功率均为 **0.0%**。
- **无竖直拉力（w/o Force）：** Ground / Wall / Slope 均为 **0.0%**，Platform 仅 **6.8%**；改用 RND 探索（coef 0.2）在 Ground 仅 **19.8%**、Wall/Slope 仍 **0.0%**。
- **无动作界（w/o Bound）：** 成功率高（Ground 98.8% / Wall 99.6%）但 $E_{\mathrm{feet}}$、$E_{\mathrm{smth}}$、$E_{\mathrm{engy}}$ 显著恶化（Ground 脚移 7.27 vs 1.52，平滑 9.52 vs 2.90，能耗 3.59 vs 1.35）。固定 $\beta=0.25$ 虽成功但 Wall 降至 84.6%，且扰动下能耗升高。
- **History-5** 为默认；去历史（History-0）在 Wall 上降至 **64.5%**，History-10 则略增平滑开销与能耗。

### 真机实验、Sim-to-Real Gap 与局限（§VI, §VIII, Table IV–V, Appendix B）

- **真机对比（Table IV，每场景 5 次共 20 次）：** HoST 全场景 **20/20**（Ground 5/5 $E_{\mathrm{smth}}=1.83$、Platform 5/5 $5.06$、Wall 5/5 $7.22$、$10.5^\circ$ Slope 5/5 $1.94$，整体 $4.01$）；去掉 L2C2 后降至 **11/20**（Slope **0/5**、Platform **2/5**、Wall **4/5**、整体 $6.54$）。
- **户外与扰动（Fig. 8, Fig. 10, Table V）：** 零微调泛化至木地板、倚树、石路、草坡、草地等未见地面；抗 3 kg 球冲击、软绊脚物、15° 湿滑坡动态平衡；载荷测试 4/6/8/10 kg 均 **3/3**、**12 kg（约 2× 躯干质量）2/3**（注：项目页部分视频标 6 kg / 0.5× 躯干质量）；随机力矩丢包率 0.05/0.10/0.15 均 **3/3**、0.20 降至 **0/3**。
- **Sim-to-Real PD 刚度差（§VI-B, Fig. 9b, Appendix B）：** 膝与髋横滚关节相位图显示仿真与真机关节速度存在明显差异（源于关节力矩建模 gap），因此 G1 真机部署将髋/膝 $K_p$ 从仿真 **150 / 200** 提高到 **200 / 275**；扩展到 Unitree H1（19 DoF）与 H1-2（27 DoF，仿真髋/膝 $K_p = 350$）时，真机同样将髋/膝 $K_p$ 放大至仿真 **1.5×**（见 Appendix B 与仓库 README）。
- **原文局限（§VIII）：** （1）仅用本体感知，户外从坐姿起身时曾发生与周围环境碰撞的失败；（2）仰卧与俯卧运动模式差异大，联合训练受 rollout 相互干扰影响性能下降（俯卧单独训练需收紧髋关节惩罚并用大腿朝向奖励替代小腿朝向）；（3）论文尚未演示与现有行走/操作系统的实际切换集成。

## 对 wiki 的映射

- 沉淀实体页：[HoST 人形多姿态起身（arXiv:2502.08378）](../../wiki/entities/paper-host-humanoid-standingup.md)
- 交叉补强：[Balance Recovery](../../wiki/tasks/balance-recovery.md)、[Locomotion](../../wiki/tasks/locomotion.md)、[Unitree G1](../../wiki/entities/unitree-g1.md)、[Sim2Real](../../wiki/concepts/sim2real.md)、[SD-AMP](../../wiki/entities/paper-unified-walk-run-recovery-sdamp.md)
- 原始配套：[项目页](../sites/host-humanoid-standingup-project.md)、[代码仓库](../repos/host_internrobotics.md)

## 参考来源（原始）

- Huang et al., arXiv:2502.08378, 2025
- 项目页与演示视频（见上链接）

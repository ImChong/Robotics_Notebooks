---
type: entity
tags: [paper, humanoid, standing-up, fall-recovery, unitree-g1, ppo, sim2real, whole-body-control, isaac-gym, multi-critic, shanghai-ai-lab, sjtu, hku, zju, cuhk]
status: complete
updated: 2027-01-02
arxiv: "2502.08378"
project: https://taohuang13.github.io/humanoid-standingup.github.io/
code: https://github.com/InternRobotics/HoST
original:
  - ../../sources/papers/host_humanoid_standingup_arxiv_2502_08378.md
related:
  - ../tasks/balance-recovery.md
  - ../tasks/locomotion.md
  - ../concepts/sim2real.md
  - ./unitree-g1.md
  - ./hightorque-robotics.md
  - ./paper-unified-walk-run-recovery-sdamp.md
  - ./paper-reloco-unified-locomotion-fall-recovery.md
  - ./paper-rise-humanoid-fall-recovery.md
  - ../methods/reinforcement-learning.md
sources:
  - ../../sources/papers/host_humanoid_standingup_arxiv_2502_08378.md
  - ../../sources/sites/host-humanoid-standingup-project.md
  - ../../sources/repos/host_internrobotics.md
  - ../../sources/papers/reloco_arxiv_2611_23916.md
summary: "HoST（arXiv:2502.08378，RSS 2025 系统论文 finalist）用多 critic PPO、四地形课程与竖直拉力探索，从零学习 Unitree G1 跨地面/平台/墙/坡等多姿态起身，并以 L2C2 与动作 rescaler 约束实现真机直接部署。"
authors:
  - "Tao Huang"
  - "Junli Ren"
  - "Huayi Wang"
  - "Zirui Wang"
  - "Qingwei Ben"
  - "Muning Wen"
  - "Xiao Chen"
  - "Jianan Li"
  - "Jiangmiao Pang"
---

# HoST：跨多样姿态的人形起身控制

**HoST（Humanoid Standing-up Control）** 是上海人工智能实验室等团队提出的强化学习框架（arXiv:2502.08378，**RSS 2025 Best Systems Paper Finalist**）：在 **Unitree G1** 上**不依赖预定义起身轨迹或 MoCap 参考**，从 Isaac Gym 仿真**端到端学习**起身策略，并**直接部署**到实验室与户外真机（沙发、斜坡、俯仰卧等）。官方实现：[InternRobotics/HoST](https://github.com/InternRobotics/HoST)。

> 署名核对（2027-01-02）：[arXiv:2502.08378v2 作者元数据](https://arxiv.org/abs/2502.08378v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**用「四组奖励 + 多 critic PPO + 竖直拉力课程 + 动作 rescaler 与 L2C2 平滑约束」在四类仿真地形中从零学会跨多样初始姿态的人形全身起身，并无真机 RL 微调直接部署到 Unitree G1。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |
| AI | Artificial Intelligence | 人工智能 |
| MoCap | Motion Capture | 动作捕捉，参考动作与演示数据的主要来源 |
| Isaac Gym | NVIDIA Isaac Gym | GPU 并行刚体仿真训练环境 |
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| DoF | Degrees of Freedom | 自由度，人形通常 20–50+ 关节 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| IMU | Inertial Measurement Unit | 惯性测量单元，提供加速度与角速度 |
| PD | Proportional–Derivative | 关节位置/阻抗底层控制，策略输出常为其 setpoint |
| CoM | Center of Mass | 质心，平衡与 locomotion 规划的核心状态量 |
| DR | Domain Randomization | 训练时随机化仿真参数以提升跨域鲁棒迁移 |
| Locomotion | Robot Locomotion | 足式/人形等无轮移动能力的总称 |

## 为什么重要

- **补齐 loco-manip 前置能力：** 多数行走/操作栈默认机器人已站立；HoST 把「躺/坐/跪 → 站」做成可学习的**全身协同技能**，与跌倒恢复、人机交互场景（从沙发起身）直接相关。
- **超「地面俯卧起身」：** 仿真用 **ground / platform / wall / slope** 四地形构造非平凡初始姿态，真机覆盖室内外与侧躺/俯卧，区别于仅地面参考轨迹的 RL 起身工作（论文 Table I）。
- **系统向真机约束：** 除域随机化外，用 **动作 rescaler 课程** 与 **L2C2 平滑正则** 抑制高 DoF 人形常见的暴力冲撞与振荡——与「仿真能站、真机发抖」的痛点对齐。
- **与 SD-AMP 互补：** [SD-AMP](./paper-unified-walk-run-recovery-sdamp.md) 用 **AMP 先验 + 重力门控双判别器** 统一走/跑/起身；HoST **无对抗运动先验**，专注**纯起身**与**多地形初始姿态**，可作 recovery 子技能或未来与 locomotion 策略拼接的参考。

## 核心信息

| 维度 | 内容 |
|------|------|
| **机构** | 上海人工智能实验室（Shanghai AI Lab）、上海交通大学（SJTU）、香港大学（HKU）、浙江大学（ZJU）、香港中文大学（CUHK） |
| **会议 / 版本** | RSS 2025（Best Systems Paper Finalist）；arXiv:2502.08378v2（2025-04-19） |
| **默认机体** | Unitree G1（23 DoF：腿 6×2、臂 5×2、腰 1；35 kg，高 1.32 m，机载 Jetson Orin NX） |
| **扩展机体** | Unitree H1（19 DoF）、H1-2（27 DoF）、[高擎机电 Mini Pi](./hightorque-robotics.md)（`pi_ground`）、DroidUp |
| **开源状态** | **部分/主体开源（MIT）**：[InternRobotics/HoST](https://github.com/InternRobotics/HoST) 已发布 Isaac Gym 训练、评测、轨迹可视化与 G1/H1/Mini Pi 任务脚本；DroidUp 代码待发布，全地形联合与仰俯卧联合仍在 README TODO |

## 流程总览

```mermaid
flowchart TB
  subgraph sim [Isaac Gym 训练 4096 env]
    terr["四地形初始化<br/>ground / platform / wall / slope"]
    hist["本体感知 + 5 帧历史"]
    stage["三阶段奖励<br/>扶正 → 跪 → 站"]
    muc["多 critic PPO<br/>task / style / regu / post"]
    pull["竖直拉力课程 F"]
    bound["动作 rescaler β 课程"]
    l2c2["L2C2 平滑正则"]
    dr["域随机化"]
    terr --> hist --> stage --> muc
    pull --> muc
    bound --> muc
    l2c2 --> muc
    dr --> muc
  end
  subgraph real [Unitree G1 真机]
    pd["PD 500 Hz / 策略 50 Hz"]
    deploy["无额外 sim2real 微调"]
    pd --> deploy
  end
  muc --> pd
```

## 核心机制（归纳）

### 1）三阶段任务 + 多 critic 奖励（§IV-B, Table VI）

- 起身按基座高度 $h_{\mathrm{base}}$ 拆为三阶段：**扶正**（$h_{\mathrm{base}} < H_{\mathrm{stage1}} = 0.45\text{ m}$）→ **起身/跪升**（$H_{\mathrm{stage1}} < h_{\mathrm{base}} < H_{\mathrm{stage2}} = 0.65\text{ m}$）→ **站立保持**（$h_{\mathrm{base}} > H_{\mathrm{stage2}}$），各阶段激活对应奖励项。
- 奖励分为 **task**（$w_{\mathrm{task}}=2.5$）、**style**（$w_{\mathrm{style}}=1$）、**regu**（$w_{\mathrm{regu}}=0.1$）、**post**（$w_{\mathrm{post}}=1$）四组；**每组分配独立 critic $V_{\phi_i}$** 单独估计 return 并用 GAE 计算组内归一化 advantage，再按权重加权聚合进 PPO。消融显示 **去掉多 critic 后四地形成功率均为 0%**。

### 2）竖直拉力探索课程（§IV-C, Appendix B）

- 训练早期对基座施加向上辅助力 $F$（初始 $200\text{ N}$，仅当躯干近竖直后生效，代码 `projected_gravity[:, 2] < -0.8`）；每当 episode 末头部高度 $h_{\mathrm{head}}$ 达标，拉力按步长 $-20\text{ N}$ 递减至 $0\text{ N}$，降低「高 DoF + 宽关节限位」下纯随机探索的失败率。

### 3）动作界与平滑（真机向，§IV-D）

- **Rescaler $\beta$：** 缩放策略输出 $p_t^d = p_t + \beta a_t$（$a_t \in [-1, 1]^{|A|}$），隐式限制力矩与运动速度；$\beta$ 随高度达标课程从 $1$ 按步长 $-0.02$ 收紧至 $0.25$，避免初始过早锁死探索。
- **L2C2：** 在相邻状态插值点 $\bar{s}_t = s_t + (s_{t+1}-s_t)\cdot u$ 上对 actor 与各 critic 加平滑正则（$\lambda_\pi = 1, \lambda_V = 0.1$），减轻真机高频振荡。

### 4）观测、地形与 sim2real（§III, §IV-E–F, Table II, Appendix B）

- **观测与网络：** $s_t = [\omega_t, r_t, q_t, p_t, \dot{p}_t, a_{t-1}, \beta]$ 叠加 **5 帧历史**；Actor 为 `[512, 256, 128]` 3 层 MLP，每个 Critic 为 `[512, 256]` 2 层 MLP；策略 **50 Hz**（每 episode 500 步 / 10 s），PD 控制在仿真为 **200 Hz**、真机为 **500 Hz**。
- **四类地形（4096 并行 env）：** Ground（平地）、Platform（高度 $20\text{–}92\text{ cm}$）、Slope（倾角 $1^\circ\text{–}14^\circ$）、Wall（倾角 $14^\circ\text{–}84^\circ$）。
- **域随机化（Table II）：** 躯干质量 $U(-2, 5)\text{ kg}$、CoM 偏移（XY $\pm 0.12\text{ m}$ / Z $\pm 0.08\text{ m}$）、连杆质量 $0.8\text{–}1.2\times$、摩擦 $0.1\text{–}1$、恢复系数 $0\text{–}1$、PD 增益 $0.85\text{–}1.15\times$、力矩 RFI $\pm 0.05\times\tau_{\lim}$、电机强度 $0.9\text{–}1.1\times$、控制延迟 $0\text{–}100\text{ ms}$、初始关节角偏移与缩放。

## 源码运行时序图

训练入口：`python legged_gym/scripts/train.py --task g1_ground --run_name test_g1`（`g1_ground` 可换为 `platform` / `slope` / `wall`），回放用 `play.py --checkpoint_path`，评测用 `scripts/eval/eval_ground.py`。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户命令行
    participant T as train.py
    participant R as task_registry
    participant E as host_ground.LeggedRobot
    participant P as OnPolicyRunner与PPO
    participant S as RolloutStorage
    U->>T: train.py --task g1_ground --run_name
    T->>R: make_env 按注册名取配置与环境类
    R->>E: 创建 Isaac Gym 仿真并注册多地形环境
    T->>R: make_alg_runner 构建 ActorCritic 与 PPO
    T->>P: learn 12000 次迭代
    loop 每次迭代的 rollout
        P->>E: step 传入策略动作
        E->>E: 动作乘 action_rescale 后算 PD 力矩并 simulate
        E->>E: 满足姿态条件时对 base 施加竖直拉力
        E->>E: compute_reward 分组 task style regu post
        E-->>P: obs 与分组奖励 与 dones
        P->>S: 存入 transition
    end
    P->>S: compute_returns 逐 critic 算优势并按组权重加权
    P->>P: PPO 更新 含策略与价值平滑正则
    P->>E: reset_idx 达高度阈值时降低拉力与 action_rescale
    P-->>U: 定期保存 model_N.pt
    U->>T: play.py 或 eval_ground.py 加载 checkpoint_path
    T->>E: 以 get_inference_policy 回放或评测
```

图依据：`InternRobotics/HoST@70bb580`（2026-12-07 核对），通读了 README、`legged_gym/scripts/train.py|play.py|eval/eval_ground.py`、`envs/__init__.py`、`utils/task_registry.py`、`envs/base/host_ground.py`（`step` / `reset_idx` / `compute_reward` / `update_force_curriculum`）及 `rsl_rl` 下的 `on_policy_runner.py`、`ppo.py`、`rollout_storage.py`；依赖 Isaac Gym 与 GPU，未下载权重、未实际运行。

## 实验与评测

| 评测维度 | 关键结果（来源：论文 Table III–V, §V–VI） |
|----------|------------------------------------------|
| **仿真协议** | 每地形 5 组 × 250 episodes（共 1250 episodes），达标高度 $h_{\mathrm{targ}}$：Slope $0.6\text{ m}$、其余 $0.7\text{ m}$；指标为成功率 $E_{\mathrm{succ}}\uparrow$、脚移距离 $E_{\mathrm{feet}}\downarrow$、平滑 $E_{\mathrm{smth}}\downarrow$、能耗 $E_{\mathrm{engy}}\downarrow$ |
| **仿真主结果** | HoST $E_{\mathrm{succ}}$：Ground **99.5%**、Platform **99.8%**、Wall **94.2%**、Slope **98.5%**（History-5 组表报 **98.6%**） |
| **核心消融** | 去多 critic（w/o MuC）：四地形均为 **0.0%**；去拉力课程（w/o Force）：Ground/Wall/Slope 均为 **0.0%**（Platform 6.8%，RND 替代在 Ground 仅 19.8%）；去动作界（w/o Bound）：Ground $E_{\mathrm{feet}}$ 恶化至 7.27（vs 1.52）、$E_{\mathrm{smth}}$ 9.52（vs 2.90）；去历史（History-0）在 Wall 降至 **64.5%** |
| **真机对比（Table IV）** | 四室内外场景各 5 次共 20 次：HoST **20/20**（整体 $E_{\mathrm{smth}} = 4.01$，其中 $10.5^\circ$ Slope 5/5 $E_{\mathrm{smth}}=1.94$）；**w/o-L2C2 仅 11/20**（整体 $6.54$，Slope **0/5**、Platform **2/5**） |
| **真机鲁棒与涌现** | 零微调泛化至木地板、石路、草坡、倚树等未见户外地形；抗 3 kg 球撞击、软绊脚物、$15^\circ$ 湿滑坡动态平衡；载荷 4/6/8/10 kg 均 **3/3**、**12 kg（2× 躯干重）2/3**（项目页部分视频另展示 6 kg / 0.5× 躯干重测试）；力矩随机丢包率 0.05/0.10/0.15 均 **3/3**、0.20 降至 **0/3** |
| **Sim-to-Real 相位诊断** | Fig. 9b 对比膝与髋横滚关节相位图，发现仿真与真机关节速度存在明显差距，指向执行器力矩建模 gap |

## 结论

**HoST 把「起身」从跟踪预定义轨迹改写成纯奖励驱动的多阶段 RL 问题；真正让它上真机的不是更强的算法，而是奖励结构的拆分与一整套动作约束。**

1. **决定性机制是多 critic：** 奖励分 task / style / regu / post 四组各自估 return 再聚合，消融显示去掉多 critic 后 **四地形成功率均为 0%**。
2. **探索靠拉力、真机靠约束：** 竖直拉力课程压低高 DoF + 宽关节限位下的探索失败率（w/o Force 仅 Platform 6.8% 可站）；**动作 rescaler β 课程 + L2C2 平滑正则** 抑制暴力冲撞与振荡（真机去 L2C2 后从 20/20 跌至 11/20，坡地 0/5）。
3. **PD 刚度与碰撞模型是真机关键补丁：** 论文相位图暴露了膝/髋力矩 gap，G1 真机须将髋/膝 $K_p$ 从仿真 150/200 上调至 200/275（H1/H1-2 约 1.5×），并用离散足踝碰撞点替代完整 mesh。
4. **地形分训、非单策略全通：** 默认按 ground / platform / wall / slope **分别训练**，全地形联合训练与仰卧/俯卧联合训练仍在 README TODO，复现时 checkpoint 必须与地形和初始躺姿匹配。
5. **定位边界清晰：** 与 [SD-AMP](./paper-unified-walk-run-recovery-sdamp.md) 统一走/跑/起身不同，HoST **无运动先验、专注纯起身**，适合作为跌倒恢复子技能接入现有全身控制栈。

## 工程实践

- **注册任务与入口（`legged_gym/envs/__init__.py`）：**
  - G1：`g1_ground`、`g1_platform`、`g1_wall`、`g1_slope`、`g1_ground_prone`（俯卧与侧躺需更严格髋关节约束，且用大腿朝向替代小腿朝向奖励）
  - 扩展机体：`h1_ground`（19 DoF）、`pi_ground`（High Torque Mini Pi）；DroidUp 在 README News（2025-05）展示效果，但代码标注 coming soon、仓库尚未包含对应任务目录
  - 命令：`train.py --task <task>` 训练、`play.py --checkpoint_path <ckpt>` 回放、`scripts/eval/eval_${terrain}.py` 带域随机化评测、`scripts/visualization/motion_collection.py` + `trajectory_*.py` 生成 3D/UMAP 轨迹图
- **仓库开源边界：** 训练、评测与轨迹可视化脚本均以 MIT 开源（PyTorch 1.10 + CUDA 11.3 + Isaac Gym + `rsl_rl` + `legged_gym`）；真机部署未随本仓单独提供完整 C++/Python 部署目录，论文与致谢注明硬件通信基于 `walk-these-ways` 与 `unitree_sdk2_python`，机载运行于 Jetson Orin NX（50 Hz 策略 / 500 Hz PD）。
- **真机调参与排错要点（论文 Appendix B + README 实操提示）：**
  - **放大髋/膝 PD 刚度：** G1 真机部署将髋/膝 $K_p$ 从仿真 `150 / 200` 调高至 `200 / 275`（约 1.33×–1.375×）；Unitree H1 / H1-2 则放大至仿真 `1.5×`。
  - **微调动作 rescaler $\beta$：** 训练终点 $\beta=0.25$ 已可起立，真机略升至 `0.3` 可进一步减轻动作顿挫（README 经验）。
  - **踝关节碰撞简化与 URDF 关键帧：** 避免用完整 mesh 作踝部碰撞体（会显著放大 sim-to-real gap），改为离散球/点近似；跨平台迁移需按机器人身高约 35% / 70% / 75% 重设阶段与头部高度阈值，并保留虚拟躯干/踝部关键帧用于奖励计算。

## 局限与风险（含常见误区）

- **纯本体感知的环境盲区（§VIII）：** 策略无视觉/深度输入，户外从坐姿等复杂位置起身时可能与周边障碍物（如椅背、台阶边缘）发生碰撞而失败。
- **仰卧与俯卧联合训练干扰（§VIII）：** 仰卧与俯卧起身运动学差异显著，直接混训会导致 rollout 相互干扰、性能下降；当前代码仍拆为 `g1_ground` 与 `g1_ground_prone` 各自训练。
- **尚未验证系统级切换集成（§VIII）：** 论文未演示与常规行走/操作控制器的实时状态切换；全地形联合策略亦仍在 README TODO。
- **常见误区 1 —「HoST = SD-AMP 的重复」：** [SD-AMP](./paper-unified-walk-run-recovery-sdamp.md) 用双判别器与重力门控解决 locomotion + recovery 的统一；HoST 不用 MoCap 判别器，主攻多初始姿态起身与系统级动作约束。
- **常见误区 2 —「直接部署 = 无 sim2real 技术」：** 论文指无额外真机 RL 微调，仍强依赖四地形初始化、域随机化、L2C2 平滑及真机髋/膝 $K_p$ 上调，并非裸策略零代价迁移。
- **常见误区 3 —「四地形 = 单个全能模型」：** 默认各任务分别出权重，跨地形/跨仰俯卧须注意任务与 checkpoint 匹配。

## 与其他工作对比

| 维度 | HoST | [SD-AMP](./paper-unified-walk-run-recovery-sdamp.md) | 轨迹跟踪 + RL（如 DeepMimic 系） |
|------|------|------------------------------------------------------|----------------------------------|
| 运动先验 | 无（纯奖励 + 多 critic） | 双 AMP 判别器 + 重力门控 | 预定义参考轨迹 |
| 任务范围 | **起身**（多初始姿态） | 走 / 跑 / 起身 **统一** | 多为地面特定姿态 |
| 真机约束 | rescaler + L2C2 显式建模 | 标准 DR + 任务奖励 | 常需额外 sim2real 技巧 |
| 典型硬件 | G1（23-DoF） | G1（29-DoF 动作维） | 视论文而定 |

论文 Table I 强调 HoST 在 **真机、无先验轨迹、超地面姿态、高 DoF、单阶段训练** 五维同时满足；与近期对照工作的定位差异：

- [RISE：感知式人形起身的测试时运动引导](./paper-rise-humanoid-fall-recovery.md) — 用视觉预测的未来身体状态，在测试时按路径、朝向或速度引导恢复动作，直接回应 HoST 缺外部感知的局限。
- [ReLoco：统一行走与跌倒恢复的行为条件运动先验](./paper-reloco-unified-locomotion-fall-recovery.md) — 用单策略行为条件 AMP 统一走跑与起身；据 ReLoco（arXiv:2611.23916v1）在 1,000 组随机静置倒地对照中，HoST 成功率 **99.9%**、起身 **1.57 s**、机械功 **10.7 kJ**（对比 ReLoco 98.3% / 2.02 s / 3.1 kJ），体现纯起身专精策略与统一行走-恢复策略在成功率、速度与能耗上的取舍。

## 关联页面

- [Balance Recovery](../tasks/balance-recovery.md)、[Locomotion](../tasks/locomotion.md)、[Sim2Real](../concepts/sim2real.md)
- [Unitree G1](./unitree-g1.md)、[高擎机电 Mini Pi Plus](./hightorque-robotics.md)、[SD-AMP 统一走跑起身](./paper-unified-walk-run-recovery-sdamp.md)
- [RISE 感知式人形起身](./paper-rise-humanoid-fall-recovery.md)、[ReLoco 统一行走与跌倒恢复](./paper-reloco-unified-locomotion-fall-recovery.md)
- [Reinforcement Learning](../methods/reinforcement-learning.md)

## 参考来源

- [Learning Humanoid Standing-up Control across Diverse Postures（arXiv:2502.08378）](../../sources/papers/host_humanoid_standingup_arxiv_2502_08378.md)
- [HoST 项目页](../../sources/sites/host-humanoid-standingup-project.md)
- [InternRobotics/HoST 代码仓库](../../sources/repos/host_internrobotics.md)
- [ReLoco 论文核对归档（arXiv:2611.23916v1）](../../sources/papers/reloco_arxiv_2611_23916.md) — 与 HoST 在 1000 组随机静置倒地上的成功率/时间/能耗对照（2026-11-21）

## 推荐继续阅读

- [arXiv:2502.08378](https://arxiv.org/abs/2502.08378) — 完整方法与评测协议
- [项目页演示](https://taohuang13.github.io/humanoid-standingup.github.io/) — 真机场景视频
- [SD-AMP（arXiv:2605.18611）](https://arxiv.org/abs/2605.18611) — 统一走/跑/起身的 AMP 路线对照

---
type: entity
project_id: baai-thor
tags: [paper, humanoid, rl, motion-control, body-system-stack, loco-manip-contact-survey, strong-contact, force-adaptive, whole-body-reaction, unitree-g1, baai, bit, tsinghua]
topic: [loco-manipulation, reinforcement-learning]
status: complete
updated: 2026-12-24
arxiv: "2510.26280"
project: "https://baai-aether.github.io/baai-thor/"
venue: "arXiv 2025 (v4, 2026-09-21)"
summary: "Thor（arXiv:2510.26280v4，BAAI/北理/清华/星源智）面向强接触人形移动操作，提出由准静态力矩平衡推导的 FAT2 力自适应躯干倾斜目标与上身/腰/下身三分体共享观测 RL 架构；Unitree G1 后拉峰值 167.7±2.4 N、前拉 145.5±2.0 N，真机可单手开约 60 N 防火门、拖行 1.7 t 空挡轿车（80% 成功率）。"
original:
  - ../../sources/papers/thor_arxiv_2510_26280.md
sources:
  - ../../sources/papers/thor_arxiv_2510_26280.md
  - ../../sources/sites/baai-thor-project.md
  - ../../sources/papers/humanoid_rl_stack_42_thor_towards_human_level_whole_body_reactions_fo.md
  - ../../sources/papers/loco_manip_161_survey_047_thor.md
  - ../../sources/papers/humanoid_rl_stack_42_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md
  - ../../sources/blogs/wechat_embodied_ai_lab_loco_manip_contact_survey.md
related:
  - ./paper-thor2.md
  - ./paper-motion2force.md
  - ./paper-wbi-arena.md
  - ../overview/humanoid-rl-motion-control-body-system-stack.md
  - ../overview/motion-cerebellum-category-09-compliance-contact.md
  - ../overview/loco-manip-contact-category-04-post-contact-stability.md
  - ../concepts/whole-body-control.md
  - ../methods/reinforcement-learning.md
  - ../methods/policy-optimization.md
  - ../tasks/loco-manipulation.md
---

# Thor（力自适应全身强接触控制）

**Thor**（*Towards Human-Inspired Whole-Body Reactions for Intense Contact-Rich Environments*，arXiv:2510.26280v4，v1 提交于 2025-10-30，v4 修订于 2026-09-21）研究人形机器人在大交互力强接触环境下，如何协调下肢移动、腰部姿态与上肢动作跟踪以输出高而稳定的作用力。

| 核心信息 | 内容 |
|---|---|
| 作者 | Gangyang Li（1,2）、Hongzhe Shi（1,3）、Qing Shi（2）、Youhao Hu（1）、Cong Ma（4）、Zhongyuan Wang（1）、Xinlong Wang（1）、Shaqi Luo（1, *） |
| 机构 | 北京智源人工智能研究院（BAAI）；北京理工大学（BIT）；清华大学（Tsinghua）；星源智（XYZ Embodied AI） |
| 版本 | arXiv:2510.26280v4（早期 v1–v2 标题含 *Human-Level*，v4 改为 *Human-Inspired* 并补齐容量匹配消融与 1.7 t 拖车定量表） |
| 平台 | Unitree G1（29 DoF：下肢 12 + 腰 3 + 上身 14；高 1.32 m、重 35 kg） |
| 开源状态 | 待发布（项目页标注 `Code (Coming Soon)`，`BAAI-AETHER/baai-thor` 仅含静态网页、PDF 与视频，无训练/推理代码或权重） |

> 注：机构标签已填入注册表存在的 `baai`、`bit`、`tsinghua`；**星源智（XYZ Embodied AI）** 尚未在 `schema/institutions.json` 注册（注意与仓库既有 `xyz-corp` 即艾克斯怀吉不同），因此未打对应 tag。

## 一句话定义

Thor 将 29-DoF 人形策略解耦为共享全身观测的上身、腰、下身三个独立 actor–critic，并用矢状面准静态力矩平衡推导的 FAT2 目标鼓励受力时自适应调整质心偏移与躯干倾斜，从而在无外部手部力传感条件下显著提升 Unitree G1 的强接触推拉能力。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FAT2 | Force-Adaptive Torso-Tilt | 由准静态力矩平衡导出的力自适应水平质心偏移软奖励目标 |
| ZMP | Zero-Moment Point | 零力矩点，用于推导手部力矩与质心偏移的平衡约束 |
| CoM | Center of Mass | 整机质心，FAT2 控制其相对于支撑参考点 $p_0$ 的水平偏移 |
| GMR | General Motion Retargeting | 将 VR 采集的人体上身动作重定向到 Unitree G1 的方法 |
| PPO | Proximal Policy Optimization | 联合优化三组 actor–critic 策略的强化学习算法 |
| MAE / MPJPE | Mean Absolute Error / Mean Per-Joint Position Error | 分别衡量腰部关节跟踪误差与上肢关键点位置误差 |
| EE | End-Effector | 末端执行器（本文中指双手），训练时施加随机方向与幅值外力 |

## 为什么重要

- **从柔顺转向强发力**：与强调安全和顺应的 [CHIP](./paper-hrl-stack-36-chip.md)、[GentleHumanoid](./paper-gentlehumanoid.md) 不同，Thor 聚焦如何利用全身姿态在强接触下输出更大且稳定的持续作用力。
- **把躯干倾斜写成物理可解目标**：强推强拉时人会前倾/后倾借力；FAT2 用矢状面力矩平衡给出与载荷及力臂相关的参考质心偏移 $d^*$，而非硬编码固定倾角。
- **独立腰部策略缓解目标冲突**：下肢需要随外力倾身抗扰，上身需要跟踪任务参考，腰部处于耦合枢纽；容量匹配消融验证了单独拆分腰部策略可降低大扰动下的全身跟踪误差。
- **清晰拉开后续研究谱系**：Thor 确立了「BAAI-AETHER 强接触全身控制」起点；后续 [Thor2](./paper-thor2.md) 将合成扰动与解析倾斜升级为同步运动—力示范先验，[Motion2Force](./paper-motion2force.md) 专注运动条件下的可行力轨迹数据增强，[WBI-Arena（原 ThorArena）](./paper-wbi-arena.md) 提供统一力回放与闭环评测基准。

## 流程总览

```mermaid
flowchart TB
  dataset["AMASS 动作库 / VR + GMR"] --> cmd["动作参考 R_t 与遥控指令 C_t"]
  obs["本体观测 O_t 与历史动作 A_t"] --> shared["共享观测 x_t = (O_t, A_t, C_t, R_t)"]
  priv["特权信息 P_t = (v_t, o_t, F_t)"] --> critics["三个独立 Critic: V_u, V_w, V_l"]
  shared --> critics
  shared --> upper["上身策略 pi_u (14 DoF)"]
  shared --> waist["腰部策略 pi_w (3 DoF)"]
  shared --> lower["下肢策略 pi_l (12 DoF)"]
  fat2["FAT2 奖励: d* = -M_h(p_0) / (mg)"] --> lower
  upper --> act["拼接关节目标 a_t (29 DoF, 50 Hz)"]
  waist --> act
  lower --> act
  act --> pd["PD 控制器 (500 Hz) 转力矩"]
  pd --> g1["Unitree G1 强接触执行"]
```

## 核心原理（详细）

1. **状态与命令空间（§III）**：MDP 状态为 $S_t=(O_t, P_t, A_t, C_t, R_t)$。本体观测 $O_t=(q_t, \dot{q}_t, \omega_t, g_t)$（关节角 29D、速度 29D、角速度 3D、局部重力投影 3D），上一帧动作 $A_t=a_{t-1}\in\mathbb{R}^{29}$，指令 $C_t=(v_t^{\text{lin}}, \omega_t^{\text{ang}}, \psi_t^{\text{mode}}, h_t^{\text{root}}, q_t^{w,\text{ref}})$，上身目标 $R_t=q_t^{\text{ref}}\in\mathbb{R}^{14}$。特权量 $P_t=(v_t, o_t, F_t)$（含 6D 外部力）仅在训练期输入各 critic。
2. **三分体解耦共享观测架构（§III-A）**：策略分解为 $\pi_\Theta(a_t \mid x_t)=\prod_{i\in\{l,w,u\}}\pi_{\theta_i}(a_t^i \mid x_t)$：
   - 下肢 $\pi_l$（12 DoF）：负责移动、平衡与受 FAT2 引导的力自适应姿态调整；
   - 腰部 $\pi_w$（3 DoF，pitch/roll/yaw）：专职跟踪腰部参考姿态并附带俯仰阻尼（$-1.0\,\omega_y^2$），解耦下肢抗扰倾斜与上身任务跟踪；
   - 上身 $\pi_u$（14 DoF）：跟踪 AMASS 采样（训练）或 VR+GMR 重定向（部署）的双臂参考动作。
   三组网络在同一仿真环境中联合采样、共享观测 $x_t$，各自维护独立的奖励 $r_t^i$、价值网络 $V_{\phi_i}$ 和 GAE 优势估计，以联合 PPO 目标（式 3）更新。
3. **ZMP 启发的 FAT2 力自适应躯干倾斜奖励（§III-B）**：在矢状面准静态假设（忽略质心加速度与中心角动量变化率）下，绕双足支撑参考点 $p_0=(p_{L,x}+p_{R,x})/2$（单支撑期保持冻结）列力矩平衡：
   $$M_h(p_0)=\sum_j\big[h_{j,z}f_{h,j}^x-(h_{j,x}-p_0)f_{h,j}^z+\tau_{h,j}^y\big],\quad d^*=-\frac{M_h(p_0)}{mg}$$
   令实际偏移 $d=c_x-p_0$，则误差 $e_d=d-d^*=\frac{N}{mg}(p-p_0)$，在 $N>0$ 时零误差对应 $p=p_0$。软奖励为：
   $$r_{\text{FAT2}}=\exp\!\left(-\frac{(d-d^*)^2}{s_d^2}\right)$$
   其中 $s_d^2=0.0225$、下肢奖励权重 2.0（表 IV）。单支撑期 $p_0$ 可能落在支撑区外，此时 FAT2 仅作姿态先验而非硬约束。
4. **两阶段课程与域随机化**：先在低外力扰动下建立稳定运动，再提升至极端外力并对末端力大小和方向施加高斯域随机化，同时缩小 sim2real 差距。

## 源码运行时序图

**不适用**：截至 2026-12-24，[项目页](https://baai-aether.github.io/baai-thor/) 标注 `Code (Coming Soon)`；对应 GitHub 仓库 `BAAI-AETHER/baai-thor` 仅存放静态网页、`Thor.pdf`、图片与视频素材，无训练、推理或部署代码及模型权重。

## 工程实践

| 项 | 核实参数 / 结论 |
|---|---|
| 仿真与训练 | Isaac Gym，4096 并行环境，单张 NVIDIA RTX 4090，两阶段课程各约 **3.4 小时** |
| 主要 PPO 超参（表 I） | 隐藏层 `[512, 256, 128]`、学习率 `5e-4`、$\gamma=0.98$、$\lambda=0.95$、$\epsilon_{\text{clip}}=0.15$、$c_v=0.9$、$c_e=0.02$、target KL `0.01`、rollout $T=24$、迭代 `1e4`、摆动足高度 $z^\star=0.12\text{ m}$ |
| 部署频率 | 3 个 actor **50 Hz** 推理并拼接 29-DoF 关节位置目标；**500 Hz** PD 控制器输出电机力矩 |
| 关键奖励权重（表 IV） | 通用正则：动作率 `-0.5`、力矩 `-1e-5`、速度 `-1e-3`、加速度 `-2e-7`、关节限位 `-5.0`；下肢：速度跟踪 `2.0/1.5/3.0`、摆动足高 `-15.0`、滞空 `5.0`、FAT2 `2.0`、失败终止 `-450.0`；腰部：姿态跟踪 `3.0`、pitch 阻尼 `-1.0`；上身：姿态跟踪 `4.0`、末端速度平滑 `-0.1`（均乘以 $\Delta t=0.02\text{ s}$） |
| 开源状态 | `Code (Coming Soon)`；暂不可直接复现 |
| 遥操作接口 | VR 上身动作经 GMR 重定向到双臂，配合遥控器速度/模式指令 |

## 实验与评测

### 真机峰值拉力与消融（表 II，每条件 20 次，10 s 稳定拉拽窗口，Mean ± SE）

| 类别 | 方法 | 后拉 $F_{db}^{180^\circ}$ (N) | 前拉 $F_{df}^{0^\circ}$ (N) | 单手后拉 $F_{sb}^{180^\circ}$ (N) | 单手前拉 $F_{sf}^{0^\circ}$ (N) | 站立 $F_{dp}^{135^\circ}$ (N) |
|---|---|---:|---:|---:|---:|---:|
| 对比 | **Thor** | **167.7 ± 2.4** | **145.5 ± 2.0** | **147.5 ± 4.9** | **78.2 ± 5.0** | **127.4 ± 3.3** |
| 对比 | FALCON | 99.3 ± 1.3 | 83.3 ± 2.7 | 92.4 ± 6.2 | 78.1 ± 4.5 | 97.8 ± 3.2 |
| 对比 | HEFT | 91.9 ± 13.1 | 82.6 ± 4.2 | 79.8 ± 4.9 | 51.0 ± 1.0 | 54.0 ± 4.6 |
| 对比 | Homie | 62.3 ± 3.7 | 48.1 ± 2.9 | 51.8 ± 5.4 | 59.6 ± 1.5 | 40.7 ± 2.3 |
| 对比 | SONIC | 55.4 ± 1.3 | 44.2 ± 4.3 | 41.5 ± 8.1 | 44.3 ± 6.7 | 44.4 ± 3.4 |
| 消融 | Thor1（2 策略 + FAT2） | 138.4 ± 5.4 | 128.0 ± 3.5 | 104.6 ± 2.4 | 72.5 ± 2.7 | 103.5 ± 1.5 |
| 消融 | Thor2（3 策略，无 FAT2） | 104.6 ± 4.6 | 103.6 ± 3.9 | 98.5 ± 2.1 | 70.3 ± 3.0 | 98.4 ± 1.6 |

- **双组件互补**：在三分体下加 FAT2 使双臂后拉 +60.3%、前拉 +40.4%；在保留 FAT2 下独立腰部策略（Thor vs. Thor1）使后拉 +21.2%、前拉 +13.7%；图 5 的参数量匹配（差 <1%）1/2/3 策略仿真对比显示，三分体在大外力下腰部 MAE、上身 MPJPE 和平面速度误差增长均更慢。
- **表 II 边界**：论文中站立测试的 7 个配置里 Thor 在 6 个上优于最佳基线（仅个别方向如 $45^\circ$ 上略低于部分基线，全文表 II $F_{dp}^{45^\circ}=59.2\pm2.3$ N）。注：消融变体 `Thor2` 是本文的三策略无 FAT2 对照，**不同于**后续独立论文 [Thor2](./paper-thor2.md)。

### 真机四项强接触任务成功率（表 III，每任务 20 次）

| 任务 | Thor | FALCON | HEFT | SONIC |
|---|---:|---:|---:|---:|
| 提 10 kg 水袋（Water lifting） | **100%** | 90% | 95% | 75% |
| 推 60 kg 轮椅（Wheelchair pushing） | **95%** | 85% | 85% | 20% |
| 单手开约 60 N 防火门（Fire-door opening） | **85%** | 60% | 15% | 0% |
| 拖 1.7 t 空挡轿车（>5 m，两名成人） | **80%** | 0% | 0% | 0% |

另据项目页，早期拖车视频使用约 1,400 kg 车辆+负载，v4 新增独立 1.7 t 轿车定量测试；页面还展示了拉 70 kg 负载货架（约 130 N）、开冰箱门与无外部力传感擦白板演示。

## 与其他工作对比

| 维度 | Thor (v4) | [Thor2](./paper-thor2.md) | [FALCON](./paper-loco-manip-161-109-falcon.md) | [CHIP](./paper-hrl-stack-36-chip.md) | [GentleHumanoid](./paper-gentlehumanoid.md) |
|---|---|---|---|---|---|
| 核心落点 | 强接触全身大力反应 | 对齐运动—力先验的带载全身跟踪 | 力自适应双 agent 移动操作 | 连续可调末端柔顺 | 上半身接触柔顺与限力 |
| 关键机制 | FAT2 准静态 CoM 偏移 + 上/腰/下三分体共享观测 RL | 同步 VR+双手力示范 + 动力学可行缩放 + 有界特征残差 | 下肢抗扰 + 上肢力交互双 agent + 3D 力课程 | hindsight perturbation 重构跟踪目标 | 肩-肘-腕虚拟阻抗参考动力学 |
| 力源与传感 | 训练期随机合成末端力；部署无力传感 | 自采 20 h+ 配对力 + 45 h+ 公开动作随机力；部署无力传感 | 隐式力补偿 | compliance command | 虚拟阻抗 + 安全阈值 |
| 代表结果 | G1 后拉 167.7 N、拖 1.7 t 车 80% | mjlab TSR 85.33%、40 kg 拉车 14/15、VLA 推车 +50 pp | 拉车、开门、重物搬运 | 擦白板、搬箱演示 | 拥抱、搀扶、软物体 |

## 结论

**Thor 证明：即使没有外部手部力传感，只要把受力方向与全身质心倾斜显式绑定（FAT2）并解耦腰部控制，35 kg 级人形也能稳定输出近半倍体重的持续拉力。**

1. **FAT2 是峰值拉力的主要来源** — 在三分体策略下加入 FAT2 使后拉均值提升 60.3%、前拉提升 40.4%，显著高于单纯网络拆分带来的增益。
2. **独立腰部策略主要解决大载荷下的跟踪干扰** — 参数量差 <1% 的容量匹配消融表明，腰部单独建模同时改善了腰部 MAE、上肢 MPJPE 和移动速度跟踪，并再为后拉/前拉贡献 21.2% / 13.7% 增量。
3. **10 s 稳定窗指标比瞬时峰值更可信** — 表 II 排除了收绳瞬态与失稳尖峰，同时表 III 证明拉力差距直接转化为开门（85% vs. 60%/15%/0%）和拖 1.7 t 车（80% vs. 0%）的成功率分化。
4. **合成扰动 + 启发式倾斜仍是阶段性方案** — 它难以支持通用全身动作轨迹的相位耦合带载跟踪，这正是后续 [Thor2](./paper-thor2.md) 和 [Motion2Force](./paper-motion2force.md) 切入的核心问题。
5. **当前仍不可复现** — 代码标注 `Coming Soon`，选型时不能将 Thor 当作开箱即用的开源低层基座。

## 局限与风险

- **仅覆盖短时交互（§V）**：不同地面摩擦下的持续物料搬运、执行器热极限与长时重复运行一致性均未系统评估。
- **无外部力传感与精细力控**：白板等接触任务存在较大接触力与冲击风险，不适用于灵巧手或高精度装配场景。
- **强力安全边界**：167 N 级拉力用于人机共处环境时需严格隔离与急停保护。
- **未开源**：无法复现 FAT2 实现细节、课程调度与三分体策略权重。

## 关联页面

- [Thor2：对齐运动—力先验的人形全身控制](./paper-thor2.md) — 同一研究线的后续工作，从解析倾身与合成力升级为配对运动—力先验
- [Motion2Force：运动条件交互力增强](./paper-motion2force.md) — 面向无力传感动捕数据的物理可行双手力轨迹增强
- [WBI-Arena（原 ThorArena）](./paper-wbi-arena.md) — 统一力回放与分层闭环物理交互评测基准
- [FALCON](./paper-loco-manip-161-109-falcon.md) · [CHIP](./paper-hrl-stack-36-chip.md) · [GentleHumanoid](./paper-gentlehumanoid.md)
- [Whole-Body Control](../concepts/whole-body-control.md) · [强化学习](../methods/reinforcement-learning.md) · [策略优化](../methods/policy-optimization.md) · [Loco-Manipulation](../tasks/loco-manipulation.md)
- [Loco-Manip 接触分类 04：接触后如何稳住](../overview/loco-manip-contact-category-04-post-contact-stability.md) · [运动小脑 · I 柔顺接触](../overview/motion-cerebellum-category-09-compliance-contact.md)
- [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [Thor arXiv v4 原文归档](../../sources/papers/thor_arxiv_2510_26280.md)
- [Thor 官方项目页核查](../../sources/sites/baai-thor-project.md)
- [历史编译归档：人形 RL 身体系统栈 42/42](../../sources/papers/humanoid_rl_stack_42_thor_towards_human_level_whole_body_reactions_fo.md)
- [历史编译归档：Loco-Manip 161 047/161](../../sources/papers/loco_manip_161_survey_047_thor.md)
- Li et al., *Thor: Towards Human-Inspired Whole-Body Reactions for Intense Contact-Rich Environments*, arXiv:2510.26280v4, 2026. <https://arxiv.org/abs/2510.26280v4>

## 推荐继续阅读

- [Thor 项目页与实验视频](https://baai-aether.github.io/baai-thor/)
- [机器人论文阅读笔记：Thor](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Thor__Towards_Human-Inspired_Whole-Body_Reactions_for_Intense_Contact-Rich_Environments/Thor__Towards_Human-Inspired_Whole-Body_Reactions_for_Intense_Contact-Rich_Environments.html)
- [WBI-Arena 项目页](https://baai-aether.github.io/WBI-Arena/)

---
type: method
tags: [imitation-learning, character-animation, parkour, heading-control, amp, motion-tracking, human-scene-interaction, tog, cmu, nvidia, sfu]
status: complete
updated: 2026-12-07
related:
  - ../entities/paper-hil-hybrid-imitation-learning.md
  - ./deepmimic.md
  - ./amp-reward.md
  - ./ase.md
  - ./mtrg-reference-goal-driven-rl.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/hil_hybrid_imitation_learning_arxiv_2505_12619.md
  - ../../sources/sites/hil-project.md
  - ../../sources/repos/hybrid-motion-imitation.md
original:
  - ../../sources/papers/hil_hybrid_imitation_learning_arxiv_2505_12619.md
summary: "HIL（TOG 2026）在并行多任务 RL 中联合 motion tracking 与场景条件 AMP，用统一 goal-conditioned 观测训练可组合跑酷特技与 heading 控制的物理角色策略；官方代码未开源。"
---

# HIL: Hybrid Imitation Learning（混合模仿学习）

**HIL**（*Hybrid Imitation Learning for Dynamic Athletic Control*，[ACM TOG 2026](https://jiashunwang.github.io/HIL/)，[arXiv:2505.12619](https://arxiv.org/abs/2505.12619)）由 CMU、NVIDIA 与 SFU 提出，将 **逐帧 motion tracking** 与 **AMP 式对抗模仿** 放在同一策略、同一观测空间里并行训练。物理仿真角色既能精确学会跑酷参考动作，又能在新障碍布局中组合 vault、plyo 等技能，并在 **heading / facing** 任务上扩展至更大规模 MoCap 库。论文实体与评测数字见 [HIL 论文实体](../entities/paper-hil-hybrid-imitation-learning.md)。

## 一句话定义

**去掉显式相位与未来参考姿态，用场景点云或方向目标充当统一空间条件，在同一 goal-conditioned 策略与共享 style 判别器下并行训练「精确 motion tracking」与「自适应对抗模仿」。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| HIL | Hybrid Imitation Learning | 跟踪 + 对抗模仿的并行多任务框架 |
| AMP | Adversarial Motion Prior | 判别器提供 style reward 的运动先验 |
| AIL | Adversarial Imitation Learning | 用对抗信号匹配参考运动分布的模仿范式 |
| PSI | Perturbed State Initialization | 参考初始状态加扰动以提升过渡鲁棒性 |
| PD | Proportional-Derivative Control | 关节力矩由目标位置/速度误差计算 |
| SMPL | Skinned Multi-Person Linear Model | 论文采用的参数化人体网格与骨骼模型 |
| DTW | Dynamic Time Warping | 评估生成动作与参考时序对齐距离的指标 |

## 为什么重要

跑酷类 **人–场景交互** 同时需要：(1) 参考级动作保真；(2) 按障碍改技能与顺序。纯 tracking 难 OOD；纯 AMP 易 mode collapse。HIL 用**共享 style 判别器**把两路训练桥接起来，并发现**场景点云 / 方向 goal** 可在无相位输入时充当**空间相位**。TOG 定稿用 heading 任务证明同一配方也能吃 ASE 级 MoCap，而不仅是 30 秒互联网跑酷视频。

## 主要技术路线

```mermaid
flowchart LR
  subgraph data [数据]
    V[视频 / MoCap]
    P[姿态重建或现成捕捉]
    A[场景标注或方向 goal]
  end
  subgraph train [并行多任务训练]
    T[Motion tracking<br/>r_track + r_style]
    F[Parkour / heading<br/>r_task + r_style]
    D[条件判别器 D]
  end
  V --> P --> A --> T
  A --> F
  T --> D
  F --> D
  T --> PI["统一策略 π(s, g)"]
  F --> PI
```

## 核心机制

### 1. 双模式并行与共享 Style 奖励

HIL 先用纯 motion tracking 预训练 4B 样本，再在 50% tracking / 50% 对抗模仿的并行环境中联合训练 2B 样本：

- **Motion tracking 模式**：最小化角色与参考在局部关节位置、旋转、线速度、角速度及根高上的指数跟踪误差，并加关节力矩功耗惩罚 \(\sum_j \|\tau_j \dot q_j\|\)（式 2）；同时叠加与任务模式同权的共享 style reward \(r_t^{style}\)（权重各 0.5）。
- **对抗模仿模式（AMP）**：跑酷任务以当前/上一步根位置到目标 \(l_t\) 的距离缩减量 \(\|p_{t-1}^{root}-l_{t-1}\|_2 - \|p_t^{root}-l_t\|_2\)（截断至 \([0, 0.05]\)）加到达一次性奖励作为 \(r_t^{task}\)；heading 任务鼓励根速度对齐目标方向 \(\hat d_t\)（目标速率 \(v^*=1.2\)）并让朝向对齐 \(\hat f_t\)（式 6）。

### 2. 统一 Goal-Conditioned 观测（无相位 / 无未来参考）

策略 \(\pi(a_t \mid s_t, g_t) = \mathcal{N}(\mu_\pi(s_t, g_t), \Sigma_\pi)\) 仅接收角色状态 \(s_t=(h_t, p_t, q_t, \dot p_t, \dot q_t)\) 与目标条件 \(g_t\)，**不输入时间相位或未来参考姿态**，使两种模式共享同一观测接口：

- **跑酷**：\(g_t=(c_t, l_t)\)，其中 \(c_t\) 为距根部最近的 \(N=60\) 个场景表面点（180 维），\(l_t\) 在 tracking 时取参考未来 1–2 s 根位置，在 AMP 时取前方障碍附近并叠加 \(\mathcal{N}(0, 0.2)\) 噪声。
- **Heading**：\(g_t=(\hat d_t, \hat f_t)\)，均为地面平面 2D 单位向量；对照实验表明只看方向条件的 tracker 虽比显式未来姿态 tracker 收敛略慢，但仍能稳定跟完参考片段（论文 Fig. 11）。

### 3. 场景条件判别器

判别器 \(D(s_{t-n:t}, c_{t-n:t})\) 接收过去 \(n=10\) 步连续状态转移（骨盆局部线/角速度、各关节局部旋转与速度、手脚末端 3D 局部位置）及最近 \(N=60\) 个场景点（Appendix B.2），以带梯度惩罚的二分类交叉熵训练，输出 \(r_t^{style}=-\log(1-D)\)。在跑酷中，\(D\) 同时约束「动作像人」和「技能贴合障碍几何」；去掉场景点云后，技能准确率从 **0.66** 骤降至 **0.38**。heading 任务去掉 PointNet 与点云输入。

### 4. PSI、提前终止与 Critic 任务指示

- **PSI（Perturbed State Initialization）**：在参考初始状态上加高斯扰动，弥合技能 A 终点与技能 B 起点的分布缺口，显著减轻 mode collapse 并提升串联完成率。
- **提前终止（ET）**：tracking 中任一关节偏离参考 \(>0.5\text{ m}\) 终止；跑酷 AMP 摔倒或偏离目标 \(>2\text{ m}\) 终止；heading 头高 \(<0.3\text{ m}\) 终止。
- **Critic 任务指示 \(k_t\)**：Actor 不见 \(k_t\)，但 Critic MLP 额外输入二进制任务指示 \(k_t\) 以区分两模式截然不同的奖励尺度；消融去掉 \(k_t\) 会使 critic loss 增大约 **5 倍**。

## 数据与评估

- **跑酷数据管线**：从 YouTube 收集 19 段视频（共 30 s、15 种技能），用 TRAM + 身体朝向 hint 重建 3D 姿态并修正地面朝向，交互式标注盒状障碍几何，再通过 MaskedMimic 式物理 tracker 清洗穿模、抖动与滑步，作为 tracking 目标与 AMP 正样本。
- **Heading 数据**：使用 ASE 的 sword-and-shield MoCap 数据集（约 7 分钟，包含前进、后退、转身与持械动作）。
- **跑酷评测（Table 1 & 2，障碍位姿/尺度扰动）**：HIL 取得最优 **Skill Accuracy 0.66** 与最低 **DTW Tracking Error 0.31**（总累积欧氏距离除以 1000 并按根轨迹分段对齐），Task Completion **0.74**。相比之下，Task Reward（0.81）会利用仿真退化为爬行，AMP w/ ws（0.85）反复使用单一 vault 发生 mode collapse，MaskedMimic 与 ASE 完成率均为 0.00。消融移除 `D`、`PSI`、`D` 的场景信息或 `k_t`，技能准确率分别降至 0.53 / 0.50 / 0.38 / 0.52，移除 PSI 时完成率跌至 0.52。
- **鲁棒性与跨任务混训**：训练每课 5 个随机障碍（间距 2–3 m、相对朝向 \([-20^\circ, 20^\circ]\)）；测试施加尺度/位姿高斯噪声 \(\sigma=0.05\) 时完成率 >70%，\(\sigma=0.1\) 时 >50%，在 20 个障碍序列（\(\sigma=0.03\)）上仍有约 40% 完成率；混入 SAMP 坐姿数据可实现「跑酷 + 坐椅」连续交互。
- **Heading 评测（Table 3）**：HIL 的 Direction **0.94**、Facing **0.97**、Avg Eval Return **227**，在自然度与行为多样性上优于偏窄的 AMP（Return 266）及任务分较低的 ASE（0.54 / 147）。

## 开源状态

- **官方 TOG 实现未开源**：[项目页](https://jiashunwang.github.io/HIL/) 与 Peng 组主页均未发布 TOG SMPL 角色动画的官方代码或模型权重；项目页顶部 **Unofficial Code** 按钮链接至一作仓库 [Hybrid-Motion-Imitation](https://github.com/jiashunwang/Hybrid-Motion-Imitation)。
- **非官方 G1 扩展仓**：`Hybrid-Motion-Imitation`（Holosoma + Isaac Sim）面向 29-DoF Unitree G1 箱攀与搬箱，README 写明不是官方代码，且 **没有 AMP 判别器**。时序图见实体页。

## 源码运行时序图

**不适用**：HIL（TOG 2026）官方角色动画实现未开源，[项目页](https://jiashunwang.github.io/HIL/) 未列出代码仓库，因此没有可核对的官方入口可画。唯一相关的公开仓库 [Hybrid-Motion-Imitation](https://github.com/jiashunwang/Hybrid-Motion-Imitation)（`jiashunwang/Hybrid-Motion-Imitation@c353731`，2026-12-07 核对）在 README 中自述为基于 Holosoma 的**非官方**实现，面向 29-DoF Unitree G1 箱攀与搬箱，训练入口为 `python src/holosoma/holosoma/train_agent.py exp:g1-29dof-wbt-hybrid-climb`（或 `...-hybrid-object`），评测入口为 `src/holosoma/holosoma/eval_agent.py`。该仓只复用「actor 不见逐步参考、先 track 再按 `track-ratio=0.5` 混合」的日程，代码中没有 AMP 判别器（`src` 下含 discriminator 字样的文件仅为 logger / video 配置），与本页的 tracking + 场景条件 AMP 方法不对应，故不在本方法页画时序图，其运行路径见 [HIL 论文实体](../entities/paper-hil-hybrid-imitation-learning.md) 的「源码运行时序图」节。

## 工程实践

| 工程维度 | 论文设定与落地要点（Appendix B–C） |
|----------|------------------------------------|
| **网络结构** | 跑酷策略为 2 层 2 头 Transformer（隐层 256、FFN 512）；状态/目标编码器与 PointNet 均为 `[512, 256]` ReLU MLP；Critic 与判别器为 `[1024, 512]` ReLU MLP |
| **场景表征选择** | 取距根部最近 \(N=60\) 个表面点（每盒均匀采样 15 点，180 维）；论文实测 \(10\times 10\times 10\)（20 cm 间距、2 m 范围，1000 维）体素网格在纯 tracking 上即失败 |
| **训练日程与并行规模** | 先 4B 样本纯 tracking 预训练，再 2B 样本 50/50 混合训练；Isaac Gym 4×V100 每卡 4096 并行环境、episode 长 400、120 Hz 仿真 / 30 Hz 策略 |
| **PPO 与优化超参** | \(\gamma=0.99\)，GAE \(\tau=0.95\)；策略学习率 \(2\times 10^{-5}\)，Critic 与判别器学习率 \(1\times 10^{-4}\)；固定策略噪声 \(\sigma_\pi=0.055\) |
| **奖励与防作弊细节** | \(w_{task}=w_{style}=0.5\)；跑酷进度奖励截断在 \([0, 0.05]\) 防止策略为抢分出现非自然疾跑；视频参考必须先经物理 tracker 清洗穿模与滑步 |
| **工程迁移路径** | 需场景条件动画可按本文配方复现；若面向真机人形部署并去掉对抗判别器开销，可转向同作者的 [MTRG / GfR](./mtrg-reference-goal-driven-rl.md) 或参考非官方 G1 仓（两阶段 `track-ratio` 1.0 → 0.5） |

## 局限与风险

- **非人形真机验证工作**：论文在 SMPL 物理角色（Isaac Gym）上验证，未做真机 sim-to-real 迁移；相对 [MTRG](./mtrg-reference-goal-driven-rl.md) 仍依赖对抗判别器与梯度惩罚调参，硬件落地成本更高。
- **偶发异常恢复与数据受限**：当障碍扰动较大或角色被绊倒时仍会出现不自然恢复动作；可学交互种类仍受限于已有参考动作集。
- **简化场景几何与手工标注瓶颈**：跑酷管线依赖顺序排列的盒状障碍抽象与人工几何标注，难以直接扩展到大规模非线性复杂室内/室外三维场景。
- **仿真执行器过强易被钻空**：作者指出 SMPL 模型执行器偏强，纯任务奖励基线可通过超高跳或爬行完成障碍；评估时不能只看 completion rate，必须联合 skill accuracy 与 DTW 误差核查。
- **不要混淆非官方仓与同名缩写**：[Hybrid-Motion-Imitation](https://github.com/jiashunwang/Hybrid-Motion-Imitation) 无场景点云与 AMP 判别器，不是 TOG 官方复现；[HIL-HARC](../entities/paper-hil-harc.md) 是 Hardware-in-the-Loop 真机在线 RL，仅缩写相同。

## 关联页面

- [HIL 论文实体](../entities/paper-hil-hybrid-imitation-learning.md) — TOG 评测、开源边界与 G1 仓时序图
- [Reward Design](../concepts/reward-design.md) — tracking / style 多目标奖励分解
- [DeepMimic](./deepmimic.md) — tracking 分支的理论祖先
- [AMP & HumanX](./amp-reward.md) — style / 判别器奖励
- [ASE](./ase.md) — heading 数据与无任务引导基线
- [MTRG](./mtrg-reference-goal-driven-rl.md) — 无对抗的参考塑形 + 目标泛化（人形）
- [HIL vs MTRG vs ZEST 跑酷路线对比](../comparisons/hil-vs-mtrg-vs-zest-parkour-imitation.md) — 三条路线选型
- [ZEST](./zest.md) — 工业侧极简 motion imitation 与 sim2real
- [Locomotion](../tasks/locomotion.md) — 跑酷与障碍穿越任务挂接
- [PACER](../entities/paper-pacer.md) — 以进展 / 终端进入 / 停止交接 / 操作员标签等过程证据重加权 VLA rollout 与人工纠正动作块（UR5e 主板拆解）

## 参考来源

- [HIL: Hybrid Imitation Learning for Dynamic Athletic Control](../../sources/papers/hil_hybrid_imitation_learning_arxiv_2505_12619.md)
- [HIL 项目页归档](../../sources/sites/hil-project.md)
- [Hybrid-Motion-Imitation 仓库归档](../../sources/repos/hybrid-motion-imitation.md)
- [arXiv:2505.12619](https://arxiv.org/abs/2505.12619)
- [演示视频](https://youtu.be/le4248gIMME)

## 推荐继续阅读

- [HIL 项目页](https://jiashunwang.github.io/HIL/) — TOG 演示与 PDF
- [AMP 原始论文](https://arxiv.org/abs/2104.02180) — style reward 来源
- [MTRG 演示视频](https://youtu.be/9NamvWhtFPM) — 同人形跑酷主题的参考–目标解耦路线

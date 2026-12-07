---
type: entity
tags: [paper, humanoid, reinforcement-learning, unsupervised-rl, bfm, behavior-foundation-model, motion-tracking, contrastive-learning, temporal-distance, whole-body-control, unitree-g1, roboparty, mjlab]
status: complete
updated: 2026-12-07
venue: "2026 · RoboParty Lab"
code: https://github.com/Roboparty/UFO
summary: "TeCH：RoboParty Lab 基于 TLDR 对比时间距离表征的无监督人形全身控制；隐空间密集进度奖励 + off-policy 训练，零样本跟踪/目标到达；G1 上跟踪精度对标 SONIC(TER.) 且 GPU 小时降近两个数量级，真机抗扰与跌倒恢复优于监督跟踪基线。"
related:
  - ../overview/roboparty-lab-party-os-technology-map.md
  - ./roboparty-ufo.md
  - ./party-os.md
  - ./paper-bfm-zero.md
  - ./nvidia-sonic.md
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ../overview/bfm-category-01-forward-backward-representation.md
  - ./unitree-g1.md
  - ./mjlab.md
sources:
  - ../../sources/sites/company-roadmap-date-audit-2026-10-08.md
  - ../../sources/sites/roboparty_lab_tech_humanoid_control.md
  - ../../sources/repos/roboparty_ufo.md
  - ../../sources/blogs/wechat_roboparty_lab_party_os_3_tools.md
original:
  - ../../sources/sites/roboparty_lab_tech_humanoid_control.md
  - ../../sources/repos/roboparty_ufo.md
---

# TeCH：基于对比表征学习的时间距离建模，用于人形机器人全身控制

## 一句话定义

**TeCH 用基于 TLDR 的对比时间距离表征替代 Forward–Backward（FB）值分解来构造密集隐空间进度奖励，并在 off-policy 无监督训练中叠加风格判别与非对称特权正则，以单卡级算力开销获得紧致跟踪、不连续目标到达与真机跌倒自主起身能力。**

**TeCH**（*Temporal Distance modeling via Contrastive representation learning for Humanoid whole-body Control*，[RoboParty Lab 成果页](https://lab.roboparty.com/outputs/tech)）提出一种 **基于 TLDR 对比时间距离表征** 的无监督人形全身控制框架：在隐空间中建模时间可达性，用 **距离变化构造密集进度奖励**，以 off-policy 方式学习可 prompt 的统一策略，并 **零样本** 支持运动跟踪与离散目标到达。

> **工程落点：** 方法已集成于 [UFO](./roboparty-ufo.md)（MJLab backend）；与 [BFM-Zero](./paper-bfm-zero.md) 的 FB 表征形成 **同框架不同表征** 的对照线。

## 一句话定义

TeCH 是 RoboParty Lab 把 TLDR 时间距离表征用于人形无监督控制的方法：通过学习隐空间的时间可达性与进度奖励，训练一个能零样本跟踪运动轨迹并到达目标姿态的策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| TeCH | Temporal Distance modeling via Contrastive RL for Humanoid WBC | 本文无监督人形全身控制方法 |
| TLDR | TemporaL Distance Representation | 对比学习时间可达性的无监督 RL 范式 |
| FB | Forward–Backward Representation | BFM-Zero 等使用的值分解潜空间 |
| BFM | Behavior Foundation Model | 可复用、可 prompt 的身体运控基座 |
| WBC | Whole-Body Control | 全身协调控制 |
| EMD | Earth Mover's Distance | 动作分布匹配消融指标 |

## 为什么重要

- **补 TLDR 人形落地空白：** [TLDR](https://arxiv.org/abs/2407.08464) 在对比时间距离表征上已验证，但 **真实人形全身控制** 上的系统评测此前不足；TeCH 给出与 [BFM-Zero](./paper-bfm-zero.md)、[SONIC](./nvidia-sonic.md) 的 **首套人形无监督 RL 对照**。
- **相对 FB 的结构性优势：** FB 依赖 **linear MDP** 假设，在富接触高维人形上易表征退化；TeCH 直接优化时间距离目标，**全局根部旋转漂移** 明显优于 BFM-Zero（页面展示快速 360° 旋转）。
- **训练成本数量级差异：** 页面称 **单卡 GPU + 数小时 LAFAN1** 即可训练，相对 SONIC **128 GPU × 3 天** 降近 **两个数量级** GPU 小时与环境样本。
- **零样本双任务接口：** 同一预训练策略无需微调即可做 **轨迹跟踪**（滑动窗口聚合隐条件）与 **不连续目标到达**（单点隐嵌入）——纯跟踪方法（如 SONIC）在姿态跳变上挣扎。
- **真机鲁棒性信号：** 外力扰动、跌倒后可自主站起；与 BFM-Zero 同属无监督探索覆盖的非标准状态，优于依赖模仿监督的跟踪器。

## 流程总览

```mermaid
flowchart TB
  subgraph pretrain [无监督预训练]
    roll["roll 伪目标 g_t<br/>多步时间依赖"]
    enc["共享编码器 φ_ψ<br/>对比损失 L_TE"]
    reward["密集进度奖励 r_tldr<br/>‖z−z̄(s_t)‖ − ‖z−z̄(s_{t+1})‖"]
    mix["隐目标 z 混合采样<br/>随机 / 在线 / 专家"]
    actor["策略 π_θ(a|o,z)<br/>多 critic 联合优化"]
    roll --> enc --> reward --> actor
    mix --> actor
  end
  subgraph infer [零样本推理]
    track["轨迹跟踪<br/>z_t = Σ w_{t'} φ(s_{t'})"]
    goal["目标到达<br/>z_g = φ(s_g)"]
    real["真机部署 · 抗扰 · 恢复"]
    actor --> track & goal --> real
  end
```

## 核心机制（归纳）

### 1）时间距离表征学习

- 对 $(s_t, s_{t+1})$ 构造 $g_t = \mathrm{roll}(s_{t+1})$，超越单步相邻性建模 **多步动力学**。
- 编码器 $\phi_\psi$ 将 $s_t, s_{t+1}, g_t$ 映射到统一隐空间；$L_{TE} = -J_{dist}(\phi_x, \phi_g) + \lambda C_{step}(\phi_x, \phi_y)$ 分离远距离状态对并平滑相邻步。
- **与 FB 差异：** 不分解 forward/backward successor measure，避免间接分解带来的 **全局相位与根部漂移** 近似误差。

### 2）密集进度奖励与探索

- $r_{tldr}$ 衡量朝隐目标 $z$ 的 **逐步接近**——正奖励当下一隐状态更近目标。
- 隐变量 $z$ 来自 **高斯/超球随机**、**当前策略可达目标**、**专家轨迹嵌入** 三源混合。
- TeCH 额外按 **时间可达性估计** 动态调整目标采样：早期偏远距离探索，后期聚焦高回报区域。

### 3）真机迁移组件

遵循 BFM-Zero 实践：**非对称训练**（特权 critic）、**域随机化**、**辅助稳定性/限位/动作变化率** 目标、**风格判别器** 对齐人类运动分布。

### 4）零样本下游接口

| 任务 | 隐条件构造 | 特点 |
|------|------------|------|
| **目标到达** | $z_g = \phi(s_g)$ | 支持躺→坐→站等不连续恢复 |
| **轨迹跟踪** | 前瞻窗口加权聚合 $\phi(s_{t'})$ | 比 FB 更紧的逐步跟踪行为 |

> TeCH **不提供** FB 式统一值函数奖励优化接口；优势在 **时间可达性显式编码** 带来的跟踪紧致性。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as run_inference.sh
  participant B as 统一推断 CLI
  participant C as tracking_inference
  participant D as mjlab 环境
  participant E as 策略检查点
  A->>B: 调用 python -m ufo.inference
  B->>C: 根据 tracking 子命令导入入口
  C->>D: 根据训练配置建立环境和动作库
  C->>E: 从训练目录装载模型
  D->>C: 返回跟踪观测
  C->>D: 执行动作并更新仿真状态
```

以 UFO 的 tracking 回放命令为例，reward 和 goal 是同一 CLI 下的独立入口。

> 核对依据（2026-12-07）：[`Roboparty/UFO@f88ada15`](https://github.com/Roboparty/UFO/tree/f88ada15fcb39df3ea6b68f4a23c1a265a6570d9) 的 [`README.md`](https://github.com/Roboparty/UFO/blob/f88ada15fcb39df3ea6b68f4a23c1a265a6570d9/README.md)、[`run_inference.sh`](https://github.com/Roboparty/UFO/blob/f88ada15fcb39df3ea6b68f4a23c1a265a6570d9/run_inference.sh)、[`ufo/inference/__main__.py`](https://github.com/Roboparty/UFO/blob/f88ada15fcb39df3ea6b68f4a23c1a265a6570d9/ufo/inference/__main__.py)、[`ufo/inference/tracking_inference.py`](https://github.com/Roboparty/UFO/blob/f88ada15fcb39df3ea6b68f4a23c1a265a6570d9/ufo/inference/tracking_inference.py)、[`ufo/inference/runtime.py`](https://github.com/Roboparty/UFO/blob/f88ada15fcb39df3ea6b68f4a23c1a265a6570d9/ufo/inference/runtime.py)。

## 工程实践

- **公开运行入口：** [UFO](https://github.com/Roboparty/UFO) 的 README 分别给出 `./run_train.sh --robot g1 --agent tech --gpu-ids all`、`./run_inference.sh tracking` 与 `./run_inference.sh goal`。训练与推理时须使用相同机器人的数据、配置与 checkpoint；这些是官方入口，**不是本次实际运行结果**。
- **评测边界：** RoboParty Lab 成果页报告的 29-DoF G1 / IsaacLab 实验与 UFO 当前 README 的多机型 mjlab 工程框架属于不同呈现口径，不可直接将网页实验指标套用于任意版本的公开权重。UFO README 明确提示 **RP1 TeCH 策略尚未进行真机测试**。
- **原文范围：** 已通读[Lab TeCH 成果页](https://lab.roboparty.com/outputs/tech)的正文、实验、消融、结论与参考文献；未将无法获取的独立 PDF 声称为已通读，见[来源归档](../../sources/sites/roboparty_lab_tech_humanoid_control.md)。

## 实验与评测

> 以下数字摘自 [RoboParty Lab 成果页](https://lab.roboparty.com/outputs/tech)；同行评审版以正式论文为准。

### 平台与数据

| 项 | 设置 |
|----|------|
| 仿真 | IsaacLab · **Unitree G1**（29 DoF）；200 Hz / 50 Hz 控制 |
| 训练集 | LAFAN1（~40 段，重定向 G1） |
| 测试集 | 100-Style（3–4k 段） |
| 指标 | 关节 MAE $E_{mae}$；消融用 EMD |

### 运动跟踪（$E_{mae}$ ↓）

| 方法 | LAFAN1 | 100-Style |
|------|--------|-----------|
| SONIC | 0.2916 ± 0.1887 | 0.1522 ± 0.1049 |
| SONIC (TER.) | 0.1081 ± 0.0213 | 0.1355 ± 0.0351 |
| BFM-Zero | 0.1510 ± 0.0255 | 0.1674 ± 0.0459 |
| **TeCH** | **0.1318 ± 0.0329** | **0.1474 ± 0.0405** |

- TeCH 全轨迹指标 **优于 SONIC 全轨迹**；与 SONIC (TER.) **相当或略优**。
- 分布外扰动/跌倒后，TeCH 与 BFM-Zero 更能恢复并继续跟踪。

### 目标到达

- 21 个 LAFAN1 稳定姿态上，与 BFM-Zero **精度相当**，TeCH **到达更高效**。
- 支持躺姿→坐立→站立等 **不连续过渡**。

### 真机与表征质量

- 高动态跟踪、目标到达、**大外力推搡后自主站起**（SONIC 难从跌倒恢复）。
- **随机隐采样** rollout 产生连贯类人运动；**线性隐插值** 对应平滑物理一致轨迹。

### 默认超参（消融收敛）

- 隐维度 **D=256**；编码器 **lr=8×10⁻⁷**；**update-z-every=10**。

## 结论

**TeCH 的关键取舍是「换表征而不换框架」：用对比时间距离直接替掉 FB 的值分解，换来更紧的跟踪与更小的根部漂移，代价是放弃 FB 那种任意奖励推理接口。**

- 真正起作用的是隐空间密集进度奖励（朝隐目标每步更近即给正奖励）配合随机/在线/专家三源混合的 z 采样：跟踪 E_mae 在 LAFAN1 为 0.1318、100-Style 为 0.1474，优于 SONIC 全轨迹，与 SONIC (TER.) 相当或略优。
- 成本是它最硬的卖点：单卡 GPU + 数小时 LAFAN1，相对 SONIC 的 128 GPU × 3 天降近两个数量级 GPU 小时——但跨论文比 wall-clock 必须注明硬件与 early-termination 口径。
- 零样本双接口（轨迹跟踪用滑动窗口聚合隐条件、目标到达用单点隐嵌入）让躺→坐→站这类不连续过渡可做，这正是纯跟踪方法难覆盖的区间；真机上大外力推搡后能自主站起。
- 不适用场景要认清：需要统一值函数做 arbitrary reward inference 时应回到 [BFM-Zero](./paper-bfm-zero.md) 的 FB 路线；时间距离目标偏好最少转移步数，真机响应可能更激进、略不平滑。
- 发布形态与落地：截至入库日以 Lab 成果页为主，方法已集成于 [UFO](./roboparty-ufo.md)（MJLab backend），arXiv 与独立代码仓库须以官方后续发布为准。

## 与其他工作对比

| 对照工作 | 表征 / 训练 | 与 TeCH 的关系 |
|----------|-------------|----------------|
| **[BFM-Zero](./paper-bfm-zero.md)** | FB（forward–backward）无监督 RL | **同框架不同表征** 姊妹线；FB 依赖 linear MDP 假设，TeCH 直接优化时间距离，**根部旋转漂移** 更小、目标到达更高效 |
| **[SONIC](./nvidia-sonic.md)** | DeepMimic 式规模化监督跟踪 | TeCH 全轨迹 $E_{mae}$ **优于 SONIC 全轨迹**、与 SONIC (TER.) 相当；GPU 小时降近 **两个数量级**；SONIC 难从跌倒恢复 |
| **[TLDR](https://arxiv.org/abs/2407.08464)** | 对比时间距离表征（原范式） | TeCH 是 TLDR 在 **真实人形全身控制** 上的首套系统落地与评测 |
| **[Teacher-Student 多技能 BFM](../methods/teacher-student-multi-skill-bfm.md)** | 特权教师蒸馏多技能 | 另一条 BFM 工程路径；TeCH 走 **无监督表征**，无需多任务特权教师 |

> 跨论文比较须注明条件：SONIC 用 128 GPU 与更大数据，硬件与 early-termination 设定不同，直接比 wall-clock 不严谨。

## 工程实践

- **按论文消融固定默认训练配比：** 主实验中将隐维度设为 $D=256$、编码器学习率设为 `8e-7`，在线隐目标刷新间隔 `update-z-every=10` 步，可在收敛速度与动作分布匹配（EMD）之间取得最佳平衡。
- **直接借用 `Roboparty/UFO` 的统一训练与推理入口：** 用 `run_train.sh --robot g1 --agent tech` 启动训练，并在部署阶段严格核对 G1/RP1 各自专属的 LaFAN 数据包（README 明示 RP1 TeCH 尚未经实机测试）。

## 局限与风险

- **运动平滑性：** 时间距离目标优先 **最少转移步数**，真机响应可能比 BFM-Zero（风格判别器）更 **激进、略不平滑**。
- **无奖励优化接口：** 不能像 FB 那样统一做 arbitrary reward inference；任务边界需认清。
- **发布形态：** 截至入库日以 Lab 成果页为主；**arXiv / 独立代码仓库** 须以官方后续发布为准。
- **对比口径：** SONIC 使用 128 GPU 与更大数据；硬件与 early-termination 设定不同，跨论文比 wall-clock 须注明条件。

## 关联页面

- [平衡恢复](../tasks/balance-recovery.md) — 延伸阅读，了解受扰后维持和恢复平衡的任务。
- [UFO（Roboparty）](./roboparty-ufo.md) — 工程集成与复现入口
- [RoboParty Lab / Party OS 技术地图](../overview/roboparty-lab-party-os-technology-map.md)
- [BFM-Zero](./paper-bfm-zero.md) — FB 表征姊妹线
- [SONIC](./nvidia-sonic.md) — 监督跟踪规模化基线
- [行为基础模型](../concepts/behavior-foundation-model.md)
- [BFM 01 Forward-backward 表征](../overview/bfm-category-01-forward-backward-representation.md)
- [Unitree G1](./unitree-g1.md)

## 公司路线日期口径

2026-07-13 UFO 官方提交将公开 TLDR preset 改名为 TeCH；是方法实现命名事件，不是论文 v1 或成果网页首发。 [日期证据](https://github.com/Roboparty/UFO/commit/e3679e3264e365a42259dc258fc191e67a6b7b46)。详见[本轮日期核查](../../sources/sites/company-roadmap-date-audit-2026-10-08.md)；版本事件与原始产品首发分别记录。

## 参考来源

- [公司路线日期核查](../../sources/sites/company-roadmap-date-audit-2026-10-08.md)

- [roboparty_lab_tech_humanoid_control.md](../../sources/sites/roboparty_lab_tech_humanoid_control.md)
- [roboparty_ufo.md](../../sources/repos/roboparty_ufo.md)
- [wechat_roboparty_lab_party_os_3_tools.md](../../sources/blogs/wechat_roboparty_lab_party_os_3_tools.md)

## 推荐继续阅读

- [TeCH 成果页（RoboParty Lab）](https://lab.roboparty.com/outputs/tech)
- [UFO GitHub](https://github.com/Roboparty/UFO)
- [TLDR 原论文](https://arxiv.org/abs/2407.08464)
- [BFM-Zero 论文笔记（姊妹仓库）](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/BFM-Zero__Promptable_Behavioral_Foundation_Model_for_Humanoid_Control_Using_Unsupervised_RL/BFM-Zero__Promptable_Behavioral_Foundation_Model_for_Humanoid_Control_Using_Unsupervised_RL.html)

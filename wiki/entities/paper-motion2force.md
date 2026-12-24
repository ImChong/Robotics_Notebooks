---
type: entity
project_id: motion2force
arxiv: "2612.12764"
project: https://baai-aether.github.io/motion2force/
venue: "arXiv 2026 (v1, 2026-12-08); 项目页标 RA-L under review"
summary: "Motion2Force（arXiv:2612.12764v1，中科大/BAAI/人大）从质心动量平衡、足底摩擦锥与臂力矩预算构造逐相位可行双手力凸集，通过时间耦合 Hit-and-Run 采样为纯运动学动捕配对多条外力轨迹；仿真每任务全负载 20/20，Unitree G1 真机支持推 57–130 kg、拉 73–168 kg、搬箱 4 kg 与负重走 10 kg。"
status: complete
updated: 2026-12-24
tags: [paper, humanoid, loco-manipulation, whole-body-control, reinforcement-learning, ustc, baai, ruc]
topic: [loco-manipulation, motion-imitation]
original:
  - ../../sources/papers/motion2force_arxiv_2612_12764.md
sources:
  - ../../sources/papers/motion2force_arxiv_2612_12764.md
  - ../../sources/sites/motion2force-project.md
related:
  - ./paper-hrl-stack-42-thor.md
  - ./paper-thor2.md
  - ./paper-wbi-arena.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/reinforcement-learning.md
  - ../tasks/loco-manipulation.md
  - ../../roadmap/depth-bfm.md
  - ../../roadmap/depth-loco-manipulation.md
---

# Motion2Force：面向人形全身控制的运动条件交互力增强（Motion2Force: Motion-Conditioned Interaction-Force Augmentation for Humanoid Whole-Body Control）

**Motion2Force** 面向缺乏力传感标注的纯运动学动捕数据，无需显式建模被操作物体或额外采集力传感器数据，即可基于质心动力学与机器人约束为每段参考动作采样多条物理相容、时间耦合的双手力轨迹，用于增强全身模仿策略的抗载荷能力。

| 核心信息 | 内容 |
|---|---|
| 作者 | Dixuan Jiang、Weitao Zhang、Gangyang Li、Xueyang Feng、Yunsong Zhang、Yuanyuan Li、Yu Wang、Zhongyuan Wang、Shiwu Zhang、Wei Gao（*）、Shaqi Luo（*） |
| 机构 | 中国科学技术大学（USTC）；北京智源人工智能研究院（BAAI）；中国人民大学（RUC） |
| 版本 | arXiv:2612.12764v1 [cs.RO]（2026-12-08，8 页、8 图、1 表）；项目页采用 RA-L 匿名在审标题 *Motion-Conditioned Interaction-Force Augmentation for Whole-Body Interaction* |
| 训练底座与平台 | Unitree RL Mjlab（外部开源）；Unitree G1（35 kg） |
| 开源状态 | 未见专属源码/权重/数据（`BAAI-AETHER/motion2force` 仅含静态网页与媒体；`unitreerobotics/unitree_rl_mjlab` 是论文引用的外部训练底座，非本论文采样器实现） |

## 一句话定义

给同一段重定向参考动作配上多条与质心动量平衡、足底摩擦支撑和手臂关节力矩预算相容的双手三维力轨迹，再用这些时间平滑的外载荷增强全身动作模仿训练。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| WBC | Whole-Body Control | 协调双臂、躯干与下肢承力的全身控制 |
| LP | Linear Programming | 求整段可行初值轨迹，以及 Hit-and-Run 沿随机方向的可行步长区间 |
| RMSE | Root Mean Square Error | 29 个关节的角度跟踪误差（不含浮动基座位姿，含失败回合） |
| GRF | Ground Reaction Force | 每足 4 个支撑点处的单边地面反作用力，受多面体摩擦锥约束 |
| CDF | Cumulative Distribution Function | 在 129 点分段线性密度上通过反 CDF 对条件 Hit-and-Run 步长采样 |

## 为什么重要

- **免力传感、免场景建模**：与依赖可穿戴三轴力传感器实测配对的 [Thor2](./paper-thor2.md) 互补，Motion2Force 直接复用 LAFAN1、AMASS、BONES-SEED 等纯运动学动捕数据；也不必像显式物体仿真那样为每段动作手工搭建物体与接触场景。
- **避开物理不可行的随机外力**：随机独立采样双手方向和大小容易违反支撑与力矩预算，使策略在不可行负载上退化；基于可行凸集采样能保证训练外力与动作相位相容。
- **可反哺显式物体仿真的质量选型**：实验表明，即使在有物体模型的场景仿真里，用 Motion2Force 生成力来反推物体质量上界也比随机选上界误差更低。

## 流程总览

```mermaid
flowchart TD
    A["人体动捕 (LAFAN1/AMASS/BONES-SEED)\n与机器人惯性/力矩参数"] --> B["动作重定向\n+ 关节限位附近动量平滑修正 (Savitzky-Golay)"]
    B --> C["逐相位可行集 F_t = M_t ∩ (H_L × H_R)\n质心动量平衡 + 每足4点摩擦锥 + 臂力矩预算"]
    C --> D["序列 LP 初值 + 时间耦合条件 Hit-and-Run 采样\n(平滑项 + 过度地面制动惩罚)"]
    D --> E["相位对齐的多条双手三维力轨迹"]
    E --> F["Unitree RL Mjlab 仿真施力\n(Critic 读施加力, Actor 保持原观测)"]
    F --> G["跨仿真器评测与 Unitree G1 零样本部署"]
```

## 核心原理与方法

1. **逐相位质心动量平衡与可行集（§III-A）**：在参考节点 $t$ 上，每足取 4 个支撑点，每手建模为世界系三维点力 $\mathbf{f}_{s,t}$（$s\in\{L,R\}$），联立质心线动量与角动量平衡（含残差界 $\epsilon_F, \epsilon_\tau$）：
   $$\dot{\mathbf{p}}_t = \sum_i \mathbf{f}_{g,i,t} + \sum_s \mathbf{f}_{s,t} + m\mathbf{g} - \mathbf{e}_{F,t},\quad \dot{\mathbf{L}}_{c,t} = \sum_i(\mathbf{r}_{g,i,t}-\mathbf{c}_t)\times\mathbf{f}_{g,i,t}+\sum_s(\mathbf{r}_{s,t}-\mathbf{c}_t)\times\mathbf{f}_{s,t}-\mathbf{e}_{\tau,t}$$
   结合单边接触、多面体摩擦锥、法向总载荷界构成集合 $\mathcal{M}_t\subseteq\mathbb{R}^6$，再与手臂平动雅可比力矩预算 $-\boldsymbol{\tau}_s^{\text{bud}}\le \mathbf{J}_s(\mathbf{q}_t)^\top\mathbf{f}_{s,t}\le\boldsymbol{\tau}_s^{\text{bud}}$（奇异点附近附加力范数多胞体上限）构成的 $\mathcal{H}_{s,t}$ 取交集，得到凸可行双手力集 $\mathcal{F}_t=\mathcal{M}_t\cap(\mathcal{H}_{L,t}\times\mathcal{H}_{R,t})$。
2. **关节限位检测与动量平滑修正（§III-B）**：重定向动作进出关节限位时的速度突变会产生动量率尖峰。作者对原动量 $\mathbf{h}_k=[\mathbf{p}_k^\top, \mathbf{L}_{c,k}^\top]^\top$ 分别计算短窗（$w_s$）与长窗（$w_\ell$）Savitzky–Golay 滤波，在限位事件邻域 $\mathcal{E}$ 内平滑混入长窗估计：$\tilde{\mathbf{h}}_k=(1-\alpha_k)\mathbf{h}_k^{(w_s)}+\alpha_k\mathbf{h}_k^{(w_\ell)}$，再求导取样，不修改参考姿态与接触几何。
3. **时间耦合条件 Hit-and-Run 采样（§III-C）**：相邻采样节点施加逐手与合力变化界 $\|\Delta\mathbf{f}_{h,t}\|_\infty\le\delta$、$\|\Delta\mathbf{f}_{L,t}+\Delta\mathbf{f}_{R,t}\|_\infty\le\delta_{\text{net}}$。先用序列 LP 求整段可行初值，再固定其余节点、随机选方向 $\mathbf{d}$，用两个 LP 求可行区间 $[a_t, b_t]$，按含平滑代价（权重 0.02）与过度地面制动惩罚（权重 0.0016）的密度 $\rho_t(\lambda)\propto e^{-C_t(\lambda)}$ 在 129 个等距点上反 CDF 采样。
4. **RL 模仿训练（§III-D）**：基于 Unitree RL Mjlab，按相位插值施加生成的双手力并叠加 $\sigma=5\text{ N}$ 高斯噪声；**实际施加的双手力仅加入 critic 观测**，actor 输入与奖励保持底座原样。

## 工程实践

- **训练配置与迁移**：基于 Unitree RL Mjlab，将生成力轨迹叠加 $\sigma=5\text{ N}$ 高斯噪声后仅输入 critic 观测，actor 观测与奖励保持原底座不变；迁往新机器人时须重新标定惯性参数、足底支撑点、摩擦系数与手臂力矩预算。
- **评估与口径**：推拉真机数字为**被移动物体及支架总质量**，不是举升重量或手部力传感器读数；应将表 I 合力分布覆盖率、图 7 含失败回合 RMSE 与真机演示分开解读。

## 源码运行时序图

**不适用**：截至 2026-12-24，`BAAI-AETHER/motion2force` 仅包含静态项目网页与演示素材；论文引用的公开仓库 [unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) 为外部 RL 训练底座，不包含 Motion2Force 采样器、论文训练配置、模型权重或生成力轨迹。

## 实验与评测

### 场景合力分布覆盖率（表 I，相对模拟接触场景样本，3D 合力空间最近邻）

| 生成轨迹数 | Push (δ=5/10/20 N) | Pull (δ=5/10/20 N) | Move box (δ=5/10/20 N) |
|---:|---:|---:|---:|
| 100 | 94.56 / 99.23 / 99.89% | 55.00 / 87.03 / 95.39% | 86.83 / 94.44 / 96.99% |
| 1,000 | 99.40 / 99.88 / 99.94% | 88.42 / 95.99 / 99.14% | 94.77 / 97.00 / 98.21% |
| 2,000 | 99.71 / 99.90 / 99.94% | 91.56 / 97.77 / 99.42% | 95.73 / 97.42 / 98.47% |
| **3,000** | **99.78 / 99.91 / 99.95%** | **93.02 / 98.51 / 99.55%** | **96.12 / 97.66 / 98.60%** |

（边界：表 I 统计汇集接触阶段样本在 3D 双手合力 $\mathbf{F}=\mathbf{f}_L+\mathbf{f}_R$ 空间的近邻覆盖，不检验逐时刻相位一致性、左右手分配比例或任务成功率。）

### 跨仿真器追踪与 G1 零样本真机（§IV-B / §IV-C，图 7–8）

- **跨仿真器（每任务单策略、每负载 20 次）**：Push `{80, 120, 150, 200}` kg、Pull `{80, 120, 150, 180, 200}` kg、Move box `{0.1, 1, 2, 3, 4, 5}` kg、Walk 双手合计向下力 `0–120 N`——Motion2Force 在全部测试负载下均 **20/20 成功**；Motion Only 与 Random Force 基线在多个条件上全部失败。用生成力指导显式物体仿真的质量上界（Push 70–150 kg、Pull 80–150 kg、Move box 0.1–5 kg）也比随机上界降低误差。
- **Unitree G1 真机（35 kg 机体，每任务单策略零样本部署）**：
  - **推**：22 kg 载物支架上放 G1（35 kg）、H1（73 kg）或两者合计 → **57–130 kg**；
  - **拉**：地面 H1 或支架放 1–2 台 H1 → **73–168 kg**（项目页另含卡车拖拽双机位演示与人机拔河视频）；
  - **双手夹持搬箱**：**0.1–4 kg**；
  - **负重行走**：单手最高 **5 kg**、双手合计最高 **10 kg**。

## 与其他工作对比

| 维度 | Motion2Force | [Thor](./paper-hrl-stack-42-thor.md) | [Thor2](./paper-thor2.md) | 显式物体仿真 |
|---|---|---|---|---|
| 力来源 | 动量平衡 + 约束凸集采样 | 随机扰动 + FAT2 倾身目标 | 便携三轴力传感器实测配对 | 物理引擎物体接触求解 |
| 是否需力传感器 / 物体建模 | 均不需要 | 不需要 | 需采集期力传感器 | 需逐任务场景与物体建模 |
| 通用性与边界 | 需逐动作/单任务训策略，建模点力不含手部力矩 | 强力持续拉拽通用性高 | 单策略跨多动作且保住无载精度 | 接触几何最真实但难定负载上界 |

## 结论

**Motion2Force 把「为纯运动学动捕配物理相容外载荷」形式化为时间耦合的凸可行力集采样，在不依赖力传感器或物体建模的条件下即可显著提升单任务全身模仿的抗载能力。**

1. **相位耦合 + 物理约束是相对随机施力的核心优势** — 在全测试负载下每任务单策略达成 20/20 仿真成功，避免了随机力在支撑与力矩上的不可行组合。
2. **数据覆盖率与控制成功率须分开读** — 表 I 的 93.02–99.78% 仅反映接触阶段合力点云近邻覆盖（5 N 容差），不代表逐帧双手分配或策略通过率。
3. **生成的力范围可反哺显式物体仿真** — 即使已有物体场景，利用 Motion2Force 估算兼容质量范围也优于盲目随机挑选上界。
4. **当前局限是单任务专训与三维点力假设** — 四项真机任务各自使用独立策略，且模型未包含手部独立六轴力旋量/力矩；真机也未报每负载 20 次的定量成功率。
5. **代码尚未独立发布** — 论文引用的 `unitree_rl_mjlab` 只是训练底座，复现前需自行实现 §III-A–C 的动量修正与 Hit-and-Run 采样器。

## 局限与风险

- 迁往新机器人须重新标定惯性参数、足底支撑点、摩擦系数与手臂力矩预算。
- 仅建模双手三维点力，不含独立六轴手部力旋量（wrench）与物体碰撞几何。
- 推拉真机数字为**被移动物体及支架总质量**，不是举升重量或手部力传感器读数。
- 论文项目页注明 IEEE RA-L 匿名在审，尚未见录用依据；官方专属采样器、训练配置、权重与力轨迹均未发布。

## 关联页面

- [Thor（v4）](./paper-hrl-stack-42-thor.md) — 强接触全身反应控制前序工作
- [Thor2](./paper-thor2.md) — 实测对齐运动—力先验路线，与本文合成可行力路线互补
- [WBI-Arena（原 ThorArena）](./paper-wbi-arena.md) — 统一力回放与闭环物理交互基准
- [全身运动跟踪](../methods/whole-body-motion-tracking.md) · [强化学习](../methods/reinforcement-learning.md) · [Loco-Manipulation](../tasks/loco-manipulation.md)
- [BFM 纵深路线](../../roadmap/depth-bfm.md) · [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [arXiv 原文归档](../../sources/papers/motion2force_arxiv_2612_12764.md)
- [Motion2Force 官方项目页核查](../../sources/sites/motion2force-project.md)
- [arXiv:2612.12764v1 PDF](https://arxiv.org/pdf/2612.12764v1) · [HTML](https://arxiv.org/html/2612.12764v1)

## 推荐继续阅读

- [Motion2Force 官方项目页与真机实验视频](https://baai-aether.github.io/motion2force/)
- 先读 §III-A 的支撑与力矩约束、§III-C 的相邻相位约束，再读图 7 的成功判据（含失败回合 RMSE）和图 8 的真机工况，避免混淆合力覆盖率、仿真成功率与真机演示。

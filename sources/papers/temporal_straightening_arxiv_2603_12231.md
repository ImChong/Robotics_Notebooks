# Temporal Straightening for Latent Planning（arXiv:2603.12231）

> 来源归档（paper · JEPA / 世界模型 / 潜空间规划）

- **标题：** Temporal Straightening for Latent Planning
- **类型：** paper
- **作者：** Ying Wang, Oumayma Bounou, Gaoyue Zhou, Randall Balestriero, Tim G. J. Rudner, Yann LeCun, Mengye Ren
- **机构：** New York University, Brown University, University of Toronto
- **发表信息：** ICML 2026 Camera Ready（arXiv v1: 2026-03-12；v3: 2026-08-11）
- **arXiv：** <https://arxiv.org/abs/2603.12231>
- **HTML：** <https://arxiv.org/html/2603.12231v3>
- **项目页：** [https://agenticlearning.ai/temporal-straightening/](../sites/temporal-straightening.md)
- **代码：** [agentic-learning-ai-lab/temporal-straightening](../repos/temporal-straightening.md)（MIT，已开源）
- **核对范围：** arXiv:2603.12231v3（2026-08-11）HTML 正文 §1–§6、References 及附录 A–F（数据与环境、MPC/超参/GD vs CEM/特征维度/其他正则/余弦变体消融、线性系统 Hessian 条件数定理与余弦代理证明、Teleported-PointMaze），并对照官方项目页与 GitHub 仓库 `README.md`、`UPDATES.md`、`train.py`、`plan.py`。
- **通读：** 已完成
- **沉淀到 wiki：** [Temporal Straightening](../../wiki/entities/paper-temporal-straightening.md)

## 核心内容摘录

### 1. 问题与动机

预训练视觉编码器（如 DINOv2）擅长语义识别，但潜空间轨迹高度弯曲，导致：① 潜空间欧氏距离无法忠实代理可达测地线距离；② 梯度下降（GD）规划目标高度非凸、条件数差，迫使实践者依赖高开销的采样搜索（CEM/MPPI）。受人类视觉“知觉拉直”（perceptual straightening）假说启发，论文在 JEPA 世界模型联合训练时引入显式曲率正则。

### 2. 核心公式与架构

- **三组件世界模型：** 感官编码器 $z_t = \mathcal{E}_\phi^s(o_t)$（冻结 DINOv2 + 轻量 CNN projector，或从零训练 ResNet）、动作编码器 $\mathcal{E}_\psi^a(a_t)$、因果注意力 ViT 预测器 $f_\theta$（历史长度 $K=3$，frameskip $=5$）。
- **局部潜速度与曲率正则：** $v_t = z_{t+1}-z_t$，$v_{t+1} = z_{t+2}-z_{t+1}$，$\mathcal{C} = \frac{v_t\cdot v_{t+1}}{\|v_t\|_2\|v_{t+1}\|_2}$，$\mathcal{L}_{\mathrm{curv}} = 1-\mathcal{C}$。
- **总损失：** $\mathcal{L}_{\mathrm{total}} = \|\hat z_{t+1}-\mathrm{sg}(z_{t+1})\|_2^2 + \lambda\mathcal{L}_{\mathrm{curv}}$。使用 target 分支 `stop-grad` 防坍塌（作者指出与 VICReg/SIGReg 等正交）。
- **空间特征处理：** 对 $14\times14\times d_v$ 空间 token，消融了 `patch` / `mean` / `flatten` / `agg`（可学习 MLP 聚合头输出 128 维）四种方式；主实验使用 `agg`（预测损失在空间特征上算，曲率损失在聚合向量上算）。

### 3. 理论结果（§4 & 附录 C）

在线性潜动力学 $z_{t+1}=Az_t+Ba_t$ 与 terminal MSE 规划目标 $\mathcal{L}(\mathbf{a})=\|z_K-z_g\|_2^2$ 下：
- 定义 $\varepsilon$-直转移为 $\|A-I\|_2\le\varepsilon$；
- 规划 Hessian $H = 2J_\Phi^\top J_\Phi$ 的有效条件数等于有限时域可控性格拉姆矩阵 $\mathcal{W}_K$ 的条件数，满足：
  $$\kappa_{\mathrm{eff}}(H)\le \kappa(B)^2\left(\frac{1+\varepsilon}{1-\varepsilon}\right)^{2(K-1)}\le \kappa(B)^2 e^{6\varepsilon K}\quad(\varepsilon\le\tfrac{1}{2}).$$
- Proposition C.9 在常速与动作平滑假设下给出余弦相似度下界对 visited 方向上 $\|(A-I)\hat v_t\|_2$ 的控制界；低维动作 $d_a<d$ 仅在可控子空间 $\mathrm{range}(\mathcal{W}_K)$ 成立。

### 4. 主要实验（论文 v3 Table 1 & Table 2 & 附录）

- **环境与协议：** Wall、PointMaze-UMaze、PointMaze-Medium、PushT（均来自 DINO-WM / D4RL 数据，frameskip=5，50 测试回合 × 3 评测种子；短视界 $k=25\Rightarrow H=5$；长视界 $k=50$）。另设单向传送迷宫 Teleported-PointMaze 验证模型学到的是动力学距离而非视觉相似。
- **论文 Table 1（GD 开环 / MPC 成功率 %）：**
  - DINOv2 (patch) $14\times14\times384$（无 $\mathcal{L}_{\mathrm{curv}}$）：Wall 52.67/76.67，UMaze 35.33/80.67，Medium 40.83/76.67，PushT 56.00/66.00。
  - DINOv2 (patch)+proj $14\times14\times8$（有 $\mathcal{L}_{\mathrm{curv}}$）：Wall **90.67/100.00**，UMaze **94.00/100.00**，Medium **82.67/98.67**，PushT **77.33/85.33**。
  - ResNet (scratch) $14\times14\times8$（有 $\mathcal{L}_{\mathrm{curv}}$）：Wall 84.67/100.00，UMaze 64.67/98.67，Medium 80.67/99.33，PushT 70.67/**91.33**。
- **官方仓 `UPDATES.md` 复现差异（关键！）：** 2026-09-10 仓库修复了 `dino_global` 的 `latent_ndim` 初始化时序（恢复因果掩码）、PushT 随机目标角度包裹、以及 `TrajSlicerDataset` 快速路径绕过 train/val 索引映射的泄露问题并全量重跑 Table 1。结论不变（MPC 全部 16 格提升，开环 14/16 提升），但 ResNet $14\times14\times8$ 无拉直基线在 Wall/Medium 上显著高于论文（24.0/51.3 vs 1.3/6.7；63.3/84.7 vs 18.7/57.3），论文原表部分极端低分源自训练不稳定导致的局部坍塌。
- **长视界（$k=50$）与组合目标：** 在空间代价上叠加聚合头全局代价 $\mathcal{L}_{\mathrm{plan}}=\mathcal{L}_{\mathrm{spatial}}+0.1\mathcal{L}_{\mathrm{agg}}$ 后，ResNet 拉直模型 PushT MPC 33.33%→36.00%、Medium 98.67%。
- **GD vs CEM（L40S，Table 5）：** CEM（200×10）约慢 10×，拉直同时提升 GD 和 CEM 并显著缩小两者差距。
- **其他正则对照（B.5）：** 平滑惩罚 $\mathcal{L}_{\mathrm{smooth}}$ 和时序对比 $\mathcal{L}_{\mathrm{tc}}$ 在 PushT 上均未能带来优于拉直的收益。

### 5. 局限

- 仅覆盖 2D 仿真与连续目标条件规划；未在 3D 操作或真机上验证。
- 对称欧氏目标代价在非可逆/非对称动力学（如单向传送）下并非严格最优，作者指向 quasimetric 方向。
- 理论证明针对线性系统，非线性预测器上的雅可比乘积界仍为开放问题。
- 防坍塌默认依赖 `stop-grad`（无显式正则理论保证）。

---
type: entity
project_id: temporal-straightening
arxiv: "2603.12231"
project: https://agenticlearning.ai/temporal-straightening/
code: https://github.com/agentic-learning-ai-lab/temporal-straightening
venue: "ICML 2026 Camera Ready"
tags: [paper, jepa, world-model, planning, representation-learning, nyu, brown, utoronto]
status: complete
updated: 2026-12-29
original:
  - ../../sources/papers/temporal_straightening_arxiv_2603_12231.md
sources:
  - ../../sources/papers/temporal_straightening_arxiv_2603_12231.md
  - ../../sources/sites/temporal-straightening.md
  - ../../sources/repos/temporal-straightening.md
  - ../../sources/blogs/wechat_deepblue_lecun_jepa_10_papers_2026-12-29.md
related:
  - ./paper-lewm.md
  - ./paper-palm-multiple-shooting-wm.md
  - ./paper-when-does-lejepa-learn-world-model.md
  - ./paper-h-jepa-visual-planning.md
  - ../methods/model-predictive-control.md
  - ../methods/generative-world-models.md
summary: "Temporal Straightening（ICML 2026，arXiv:2603.12231）：在 JEPA 世界模型联合训练中加入局部潜轨迹曲率正则，使欧氏距离更忠实代理测地线距离并改善梯度规划 Hessian 条件数；MIT 官方代码与复现检查点已开源。"
---

# Temporal Straightening（潜空间规划的时间拉直正则）

**Temporal Straightening for Latent Planning**（[arXiv:2603.12231](https://arxiv.org/abs/2603.12231)，ICML 2026 Camera Ready，v3 2026-08-11）由 **纽约大学（NYU）**、**布朗大学（Brown University）** 与 **多伦多大学（University of Toronto）** 提出：受人类视觉“知觉拉直”假说启发，在 JEPA 世界模型训练时加入连续潜速度向量的余弦曲率正则，让可行轨迹在潜空间中更直，从而显著改善基于梯度的规划收敛与成功率。

## 一句话定义

**一种面向潜空间规划的 JEPA 几何正则方法：在预测损失之外显式最大化相邻潜速度向量的余弦相似度，以拉直潜轨迹、改善规划目标条件数并让简单梯度下降逼近采样搜索效果。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| JEPA | Joint-Embedding Predictive Architecture | 在潜表征空间预测未来状态的无重建世界模型框架 |
| GD | Gradient Descent | 沿可微世界模型反向传播直接优化动作序列的规划器 |
| CEM | Cross-Entropy Method | 通过群体采样与精英重拟合搜索动作序列的零阶规划器 |
| MPC | Model Predictive Control | 每步执行前段动作后重新观测并滚动规划的闭环框架 |
| GeM | Generalized Mean pooling | 仓库补充的 `scratch_resnet_gem` 编码器所用可学习池化 |

## 为什么重要

- **直指表征与规划错位：** DINOv2 等通用预训练特征语义强但轨迹高度弯曲，欧氏距离误导目标代价，迫使 [DINO-WM](../../sources/papers/temporal_straightening_arxiv_2603_12231.md) 类方法依赖高延迟 CEM/MPPI 搜索。
- **理论连接可控性：** 在线性动力学下证明 $\varepsilon$-直转移（$\|A-I\|_2\le\varepsilon$）能压制有限时域可控性格拉姆矩阵与规划 Hessian 的条件数增长。
- **与规划器改进正交：** 本页从**模型表征几何**侧改善优化地形；[PALM](./paper-palm-multiple-shooting-wm.md) 则从**求解器转录**侧（多重打靶）突破单次打靶局部极小，二者可叠加思考。
- **开源复现透明：** 官方 MIT 仓库公开了 `UPDATES.md` 对掩码尺寸、角度包裹与数据集划分泄露的修复及全量重跑表，工程参考价值高。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 纽约大学（NYU）、布朗大学（Brown University）、多伦多大学（University of Toronto） |
| 发表 | ICML 2026 Camera Ready（arXiv v1: 2026-03-12；v3: 2026-08-11） |
| 主任务 | 2D 目标到达导航与操作（Wall、PointMaze-UMaze/Medium、PushT、Teleported-PointMaze） |
| 开源状态 | **已开源**（MIT 许可，[`agentic-learning-ai-lab/temporal-straightening`](https://github.com/agentic-learning-ai-lab/temporal-straightening)，含 Google Drive 检查点与 Medium Maze 状态文件） |

## 核心原理

### 方法栈与损失

世界模型由感官编码器 $z_t = \mathcal{E}_\phi^s(o_t)$（冻结 DINOv2 + 轻量 CNN projector，或从零训练 ResNet）、动作编码器 $\mathcal{E}_\psi^a(a_t)$ 与因果注意力 ViT 预测器 $f_\theta$（历史 $K=3$，`frameskip=5`）组成。定义相邻潜速度与曲率正则：

$$v_t = z_{t+1}-z_t,\quad v_{t+1}=z_{t+2}-z_{t+1},\quad \mathcal{C}=\frac{v_t\cdot v_{t+1}}{\|v_t\|_2\|v_{t+1}\|_2},\quad \mathcal{L}_{\mathrm{curv}}=1-\mathcal{C}.$$

联合训练目标为 $\mathcal{L}_{\mathrm{total}} = \|\hat z_{t+1}-\mathrm{sg}(z_{t+1})\|_2^2 + \lambda\mathcal{L}_{\mathrm{curv}}$，默认用 target 分支 `stop-grad` 防坍塌（作者指出与 VICReg/SIGReg 正交）。对 $14\times14\times d_v$ 空间 token，预测损失作用于空间特征，而主实验使用可学习 MLP 聚合头（`agg_out_dim=128`）计算曲率损失，避免强行拉直易受局部遮挡影响的单个 patch。

### 流程总览

```mermaid
flowchart LR
  Obs["观测序列 o_t, o_{t+1}, o_{t+2}"] --> Enc["感官编码器 E_phi"]
  Act["动作与本体 a_t, p_t"] --> AEnc["动作/本体编码器"]
  Enc --> Spatial["潜状态 z_t (空间或全局)"]
  Spatial --> Pred["因果 ViT 预测器 f_theta"]
  AEnc --> Pred
  Pred --> LossP["预测损失 L_pred (target stop-grad)"]
  Spatial --> Agg["可学习聚合头 (空间特征时)"]
  Agg --> Vel["相邻速度 v_t, v_{t+1}"]
  Vel --> LossC["曲率正则 L_curv = 1 - cos(v_t, v_{t+1})"]
  LossP --> Total["联合优化 L_pred + lambda * L_curv"]
  LossC --> Total
  Spatial -. "推理期" .-> Plan["Adam 梯度下降 / MPC 滚动规划"]
```

### 理论条件数界（§4 & 附录 C）

在线性潜动力学 $z_{t+1}=Az_t+Ba_t$ 与终点 MSE 目标下，规划 Hessian $H=2J_\Phi^\top J_\Phi$ 的有效条件数等于有限时域可控性格拉姆矩阵 $\mathcal{W}_K$ 的条件数。当转移满足 $\|A-I\|_2\le\varepsilon<1$ 时：

$$\kappa_{\mathrm{eff}}(H)\le\kappa(B)^2\left(\frac{1+\varepsilon}{1-\varepsilon}\right)^{2(K-1)}\le\kappa(B)^2 e^{6\varepsilon K}\quad(\varepsilon\le\tfrac{1}{2}).$$

Proposition C.9 进一步证明在常速与动作平滑假设下，高余弦相似度可控制已访问方向上的 $\|(A-I)\hat v_t\|_2$。论文强调**纯 JEPA 预测损失也会带来隐式拉直**，显式 $\mathcal{L}_{\mathrm{curv}}$ 在此基础上进一步压低曲率并稳定训练。

## 源码运行时序图

以下时序图对齐官方仓库 [`agentic-learning-ai-lab/temporal-straightening`](../../sources/repos/temporal-straightening.md) 的 `train.py` 与 `plan.py` 实际入口（未在本地安装 MuJoCo 2.10 运行验证）：

```mermaid
sequenceDiagram
  autonumber
  actor User as 用户 CLI (Hydra)
  participant Train as train.py (Trainer)
  participant Model as 编码器 / 预测器 (cfg.model)
  participant Ckpt as 检查点快照
  participant Plan as plan.py (load_model / PlanWorkspace)
  participant Eval as PlanEvaluator & 环境

  User->>Train: python train.py --config-name train.yaml env=... training.straighten=...
  Train->>Model: init_models() 实例化 encoder/projector/action/proprio/predictor/decoder
  loop 每个训练 epoch / batch
    Train->>Model: self.model(obs, act) 计算 L_pred + lambda * L_curv
    Model-->>Train: loss, loss_components
    Train->>Model: accelerator.backward(loss) 并更新各独立优化器
  end
  Train->>Ckpt: save_ckpt() 保存模型权重与训练配置
  User->>Plan: python plan.py --config-name plan_gd[_mpc].yaml
  Plan->>Ckpt: load_model() 恢复模型并按 frameskip 折算 horizon
  Plan->>Eval: PlanWorkspace.perform_planning() 调用 planner.plan(obs_0, obs_g)
  Eval-->>Plan: eval_actions() 闭环/开环执行并记录日志与视频
```

训练期通过 `training.straighten` 切换 `False` / `cos1e-1` / `aggcos1e-1`；规划期分别通过 `plan_gd.yaml`、`plan_cem.yaml`、`plan_gd_mpc.yaml` 选择开环 GD、开环 CEM 与闭环 GD-MPC，PushT 须额外设 `objective.alpha=1`（MPC 再设 `objective.mode=staged`）。

## 工程实践

| 项 | 论文 / 官方仓库设定 |
|---|---|
| 数据集 | 复用 DINO-WM 数据（OSF）：Wall 1,920 轨、UMaze 2,000 轨、Medium 4,000 轨、PushT 18,500 轨 |
| 学习率（Table 3） | 空间 projector/ResNet `1e-5`（无拉直易退化降为 `1e-6`）；全局特征 `1e-6`；predictor 与动作/本体编码器 `5e-4` |
| 通用设置 | `batch_size=32`、`num_hist=3`、`frameskip=5`；规划 `horizon=25`、Adam `lr=0.1`、100 步、零初始化 |
| 空间维度发现 | 保留 $14\times14$ 空间网格并把通道从 384 压至 8 最优（$d_v=2$ 欠容量，$d_v=128$ 反而损害 GD 规划） |
| 仓库重要修复 | 2026-09-10 `UPDATES.md`：① 修复 `dino_global` 的 `latent_ndim` 初始化时序恢复因果掩码（commit `64a7585`）；② 修复 `TrajSlicerDataset` train/val 泄露并全量重跑 Table 1；③ 补充 `scratch_resnet_gem`（AdaJEPA 版）与 `env/wall/data` |

## 实验与评测

### 1. 短视界规划（$k=25, H=5$，GD 开环 / MPC 成功率 %）

下表同时列出 **论文 v3 Table 1** 与 **官方仓 `UPDATES.md` 全量重跑值（括号内为修正后）**：

| 编码器 | 维度 | $\mathcal{L}_{\mathrm{curv}}$ | Wall | UMaze | Medium | PushT |
|---|---|---|---|---|---|---|
| DINOv2 (CLS) | $1\times384$ | ✗ | 28.67 / 66.67（22.7 / 60.7） | 25.33 / 82.67（20.7 / 72.7） | 20.00 / 67.50（21.3 / 58.0） | 19.33 / 28.00（14.7 / 46.7） |
| DINOv2 (patch) | $14\times14\times384$ | ✗ | 52.67 / 76.67（62.7 / 80.0） | 35.33 / 80.67（31.3 / 82.0） | 40.83 / 76.67（33.3 / 72.7） | 56.00 / 66.00（46.0 / 72.0） |
| DINOv2 (patch)+proj | $14\times14\times8$ | ✗ | 80.00 / 90.67（84.7 / 92.7） | 44.00 / 81.33（56.0 / 92.7） | 72.00 / 96.67（77.3 / 97.3） | 70.00 / 78.67（66.7 / 80.0） |
| DINOv2 (patch)+proj | $14\times14\times8$ | ✓ | **90.67 / 100.00**（94.0 / 100.0） | **94.00 / 100.00**（86.0 / 100.0） | **82.67 / 98.67**（78.0 / 99.3） | **77.33 / 85.33**（70.7 / 87.3） |
| ResNet (scratch) | $14\times14\times8$ | ✗ | 1.33 / 6.67（24.0 / 51.3） | 14.67 / 66.00（11.3 / 61.3） | 18.67 / 57.33（63.3 / 84.7） | 71.33 / 70.67（68.7 / 79.3） |
| ResNet (scratch) | $14\times14\times8$ | ✓ | 84.67 / 100.00（89.3 / 100.0） | 64.67 / 98.67（75.3 / 99.3） | 80.67 / 99.33（86.0 / 100.0） | 70.67 / **91.33**（84.0 / 92.0） |

- **修正后结论仍稳健：** `UPDATES.md` 显示曲率正则在全部 16 格 MPC 上均提升，在 14/16 格开环上提升；原论文 ResNet $14\times14\times8$ 无拉直基线在 Wall/Medium 偏低源自训练不稳定。
- **注意 `PushT` 口径差异：** 本页使用 DINO-WM 数据集目标协议（与 [PALM](./paper-palm-multiple-shooting-wm.md) 构造的专家目标评测集不同，**数值不可直接横比**）。

### 2. 长视界（$k=50$）、GD vs CEM 与动力学验证

- **长视界（Table 2）：** 叠加聚合头全局代价 $\mathcal{L}_{\mathrm{plan}}=\mathcal{L}_{\mathrm{spatial}}+0.1\mathcal{L}_{\mathrm{agg}}$ 后，DINO+proj 拉直模型 PushT 开环/MPC 升至 **20.00% / 33.33%**（Medium 92.00%），ResNet 拉直模型 PushT MPC 达 **36.00%**、Medium **98.67%**。
- **GD vs CEM（Table 5，单张 L40S）：** CEM（200×10）约慢 **10×**；拉直同时提升 GD 和 CEM，在 Wall/UMaze/Medium/PushT 上将 GD 与 CEM 开环差距收窄至 0–9 pp。
- **Teleported-PointMaze（附录 F）：** 引入右墙单向传送至左墙的突变动力学后，拉直空间距离热图更贴近真实 A* 步数，且规划器能主动利用传送到达目标，证明其学到的是时间动力学而非像素外观相似。
- **其他正则对照（B.5）：** 平滑惩罚 $\mathcal{L}_{\mathrm{smooth}}$ 与时序对比 $\mathcal{L}_{\mathrm{tc}}$ 在 PushT 上均未能带来优于曲率拉直的增益。

## 结论

**Temporal Straightening 用一项极简的潜速度余弦曲率正则把“表征是否适合规划”转化为显式几何约束，在保留空间结构的前提下大幅缩小了低延迟 GD 与高开销 CEM 的差距。**

1. **优先保留空间网格并压通道：** $14\times14\times8$ 远优于将特征坍缩为 $1\times384$ 全局向量；通道过多（如 128）反而损害 GD 规划。
2. **用聚合头算曲率、用空间特征做预测：** 避免局部 patch 运动/遮挡干扰拉直约束，且长视界可叠加 $\mathcal{L}_{\mathrm{agg}}$ 改善全局距离引导。
3. **复现须看 `UPDATES.md`：** 论文旧表部分无拉直基线偏低源于训练不稳定，对比引用应同时标注是否采用 2026-09-10 修复后重跑结果。
4. **不要把 DINO-WM 数据集目标口径与专家目标口径混比：** 跨论文对比 PushT/Wall/PointMaze 时须先对齐评测集构造与动作维度。
5. **模型侧与规划器侧正交：** 本方法降低预测地形曲率，适合与 [PALM](./paper-palm-multiple-shooting-wm.md) 等多重打靶求解器或显式正则（SIGReg）联合验证。

## 与其他工作对比

| 工作 | 核心切入点 | 与本方法的关键差异 |
|---|---|---|
| DINO-WM | 冻结 DINOv2 特征 + 动作条件 ViT 预测器 + CEM | 不重塑潜空间几何，轨迹弯曲且 GD 易卡死 |
| [LeWorldModel](./paper-lewm.md) | 像素端到端两项损失（预测 + SIGReg 分布正则） | 关注防坍塌与端到端简化；本页关注轨迹曲率几何，二者正交 |
| [PALM](./paper-palm-multiple-shooting-wm.md) | 一阶增广拉格朗日多重打靶规划器 | 从**推理求解器**侧绕过局部极小；本页从**训练表征**侧拉直地形 |
| Koopman / E2C | 学习线性/局部线性动力学算子 | 强约束动力学形式；本页允许非线性预测器，仅约束轨迹曲率 |
| 平滑 / 时序对比正则 | 惩罚帧间位移或做 InfoNCE 正负样本对比 | 次优轨迹下时序远 ≠ 测地远，PushT 消融劣于曲率正则 |

## 局限与风险

- **仅 2D 仿真验证：** 未在 3D 富接触操作或真机上评测；`stop-grad` 防坍塌在更复杂视觉分布下缺少显式分布正则（如 SIGReg）那样的理论保证。
- **对称欧氏代价局限：** 在单向传送等非可逆/非对称动力学下，对称 MSE 无法精确表达方向可达性（论文指向 quasimetric 方向）。
- **理论仅限线性系统：** $\varepsilon$-直条件数界针对线性 $A,B$；非线性预测器上的雅可比乘积界仍未解决。
- **PushT 长视界漂移：** $k=50$ 时即使加拉直与组合代价，MPC 仍仅约 33–36%，长程自回归误差累积依然存在。

## 关联页面

- [LeWorldModel（LeWM）](./paper-lewm.md) — 端到端像素 JEPA 世界模型与 SIGReg 防坍塌对照
- [PALM（潜空间多重打靶规划）](./paper-palm-multiple-shooting-wm.md) — 同组（NYU / LeCun）从求解器侧互补推进潜空间梯度规划
- [When Does LeJEPA Learn a World Model?](./paper-when-does-lejepa-learn-world-model.md) — 从可辨识性角度分析何时自监督表征能恢复世界潜结构
- [H-JEPA 视觉规划](./paper-h-jepa-visual-planning.md) — 多时间尺度层级规划路径
- [Model Predictive Control](../methods/model-predictive-control.md) — 本文采用的滚动重规划闭环框架
- [Generative World Models](../methods/generative-world-models.md) — 世界模型总体方法入口
- [WAM 纵深路线](../../roadmap/depth-wam.md) — Stage 1 世界模型与动力学基座

## 参考来源

- [Temporal Straightening v3 原文通读归档（arXiv:2603.12231v3）](../../sources/papers/temporal_straightening_arxiv_2603_12231.md)
- [官方项目页归档](../../sources/sites/temporal-straightening.md)
- [官方仓库归档（MIT，含 UPDATES.md）](../../sources/repos/temporal-straightening.md)
- [深蓝AI 2026 年度十篇 JEPA 盘点归档](../../sources/blogs/wechat_deepblue_lecun_jepa_10_papers_2026-12-29.md)

## 推荐继续阅读

- [arXiv:2603.12231v3 HTML 全文](https://arxiv.org/html/2603.12231v3)
- [项目主页（含 PCA 轨迹与距离热图动画）](https://agenticlearning.ai/temporal-straightening/)
- [GitHub: agentic-learning-ai-lab/temporal-straightening](https://github.com/agentic-learning-ai-lab/temporal-straightening)

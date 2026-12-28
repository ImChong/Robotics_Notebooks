# Post-training World Models for Control

> 来源归档（paper / arXiv 全文核对）

- **标题：** Post-training World Models for Control
- **类型：** paper
- **作者：** Francesco Capuano, Tanish Baranwal, James Harvey, Alex Goldie, Uljad Berdica, Lucas Maes, Bidipta Sarkar, Mattie Fellows, Ingmar Posner, João F. Henriques, Jakob N. Foerster
- **arXiv：** [2612.29520](https://arxiv.org/abs/2612.29520)（v1，2026-12-17）
- **原文链接：** https://arxiv.org/pdf/2612.29520（无 arXiv HTML 版，已下载 PDF 并用 `pdftotext` 提取通读）
- **代码状态：** 截至 2026-12-28 原文未列公开仓库
- **机构：** 牛津大学（University of Oxford）、蒙特利尔学习算法研究所（Mila）、蒙特利尔大学（Université de Montréal）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 PDF 提取全文（第 1–5 节：Abstract、Introduction、Related Work、为何无外部策略模块、零阶 Hyperscale ES 对偶低秩扰动后训练、1,000 任务新基准评测、标准与 30× 低预算规划对比、端到端训练坍塌实验、种群规模扩展、80 个 `stable-envs` 环境、跨 DINO-WM/NanoWM 迁移及 Limitations and future work）。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **核心洞察**：JEPA 世界模型仅训练潜在动力学预测而非下游控制；若接外部可学习策略模块，策略可能补偿而非修复 WM 缺陷。因此固定无参数 CEM 规划器，直接用 **Hyperscale ES**（秩 $r=1$ 对偶低秩扰动，$P=1{,}024$ 候选，适应度标准化）在终端距离奖励 $-\|\mathbf{s}_{\mathrm{end}}-\mathbf{s}_g\|$ 上零阶后训练 WM 权重。
2. **四环境主结果（每环境 1,000 独立任务，5 种子）**：标准预算（$300\times10$，PushT $300\times30$，$T=50$）平均成功率由 LeWM 的 **67%** 升至 **88%**（TwoRoom 70.3→98.8、PushT 63.8→65.3、Reacher 77.3→94.1、Cube 56.6→93.3）；低预算（$64\times3$，$T=25$，搜索量降至 ~1/31，可支撑 15 Hz vs 5 Hz）由 **28%** 升至 **55%**。
3. **跨架构与规模验证**：在 `stable-envs` 80 个环境中无需调参即在 52/80（标准）和 62/80（低预算）显著提升；无需修改架构即可迁移至 DINO-WM（低预算四环境全升 +3.1 至 +16.4 pp；但标准预算 PushT 降 13.5 pp）与像素扩散世界模型 NanoWM（Cube 低/标准均升 +24.8/+22.6 pp）。
4. **局限**：仍依赖在线仿真交互与连续终端距离奖励（未纯离线、未纯二值稀疏）；低预算训练降低对高搜索量的依赖，而从头仅用控制目标端到端训练会表征坍塌。

## 对 wiki 的映射

- [Post-training World Models for Control 论文实体页](../../wiki/entities/paper-post-training-world-models-control.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)

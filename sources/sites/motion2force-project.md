# Motion2Force 项目页（baai-aether.github.io/motion2force）

- **核对范围：** 已读取官方项目页全文及全部链接（`https://baai-aether.github.io/motion2force/`，HTTP 200），并核查对应 GitHub 仓库 `https://github.com/BAAI-AETHER/motion2force` 顶层目录内容。
- **通读：** 已完成
- **项目名称：** motion2force — *Motion-Conditioned Interaction-Force Augmentation for Whole-Body Interaction*（页面为 IEEE RA-L 在审匿名版标题；arXiv v1 正式标题为 *Motion-Conditioned Interaction-Force Augmentation for Humanoid Whole-Body Control*）
- **URL：** <https://baai-aether.github.io/motion2force/>
- **论文：** [arXiv:2612.12764v1](https://arxiv.org/abs/2612.12764v1) · [项目页 PDF](https://baai-aether.github.io/motion2force/assets/Motion2Force.pdf)
- **网页仓库：** <https://github.com/BAAI-AETHER/motion2force>（仅含 `.nojekyll`、`index.html`、`site.js`、`style.css`、`assets/`，**非采样器或训练代码仓**）
- **代码与数据开放状态：** 未见公开入口（截至 2026-12-24 项目页未列出 Motion2Force 采样器、论文训练配置、权重或生成力轨迹下载；论文 §III-D 引用的 [Unitree RL Mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) 为外部公开训练底座，不等同于本论文源码）
- **核对日期：** 2026-12-24

## 页面要点核查

- **匿名与状态标注：** 页面署名 `Anonymous Authors / 2026`，标注 `IEEE Robotics and Automation Letters · Under review`（非已录用）。
- **核心展示：** 概述视频、训练管线图（`pipeline.webp`）、可行力凸包图（`force-sets.webp`）、全身受力分析图（`force-analysis.webp`）、3,000 条生成轨迹 5 N 容差合力覆盖率表（Push 99.78%、Pull 93.02%、Move box 96.12%），以及 G1 真机实验视频（含双机位卡车拖拽、人机拔河、推/拉载物支架、负重行走、搬箱与拖地面人形机器人）。
- **关联归档：** [motion2force_arxiv_2612_12764.md](../papers/motion2force_arxiv_2612_12764.md) · [wiki/entities/paper-motion2force.md](../../wiki/entities/paper-motion2force.md)

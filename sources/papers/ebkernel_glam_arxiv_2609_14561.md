# GLaM: Training a Latent World Model over Global Spatiotemporal Memory for Active Exploration and Navigation

- **类型：** 论文 / arXiv 预印本
- **原文：** <https://arxiv.org/abs/2609.14561v1>；[PDF](https://arxiv.org/pdf/2609.14561v1)
- **作者：** I-Tak Ieong、Ruizhi Feng、Zhaoyang Lu、Yifei Cao、Jiayao Zhao、Leon Li、Senhua Zhu、Wenbo Ding
- **机构：** 清华大学、具脑磐石（EBKernel Technologies）、美国东北大学、加州大学洛杉矶分校、上海交通大学
- **版本：** v1，2026-09-13
- **核验日期：** 2026-12-25
- **核对范围：** v1 PDF 12 页，§1–7、图1–3、表1、公式1–5与参考文献；该版本无附录，§5.4 的详细消融实验待未来发布；官方 Cog-WM 1.0 报告同步核查。公开训练/部署代码或权重未找到。
- **通读：** 已完成
- **知识节点：** [GLaM](../../wiki/entities/paper-ebkernel-glam.md)

## 原文要点

- GLaM 为预测模块，GLaM NAV 是完整系统。只以真实 RGB-D 观测更新稀疏空间记忆，预测提供计划依据而不能用于确认未观测事实。
- 历史地图 token、目标和当前位姿输入 Qwen3.5-0.8B，单次前向联合输出未来地图特征和航点隐变量。独立预训练并冻结航点 MLP 编解码器，输出归一化平面位姿增量。
- Habitat HM3D v0.2 专家回放 577 episode / 145场景 / 55,392步 / 1 fps约15.4小时，12,101 个多时间尺度训练样本。
- 同一 50% HM3D ObjectNav 子集相比作者复现的 BSC-Nav：SR 78.50→86.89%，SPL 47.70→48.35%。Astribot S1 办公室无预建图探索找植物、历史位置问答与再导航是定性真机演示，不是跨本体定量证明。

## 关联原始资料

- [Cog-WM 1.0 技术报告](../sites/ebkernel-cog-wm-1-0.md)

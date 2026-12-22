# Hand in Silhouette: Synthetic-to-Real Multi-View Hand Reconstruction via Binary Masks

- **原文：** [arXiv:2611.16339v1](https://arxiv.org/abs/2611.16339v1) · [HTML](https://arxiv.org/html/2611.16339v1) · [PDF](https://arxiv.org/pdf/2611.16339v1)
- **机构：** 东阳光未来实验室（Future Lab, HEC Group）
- **作者：** Leiyao Cui、Lecheng Ruan、Zihang Zhao
- **核对日期：** 2026-12-22。
- **核对范围：** 下载 arXiv HTML，阅读正文 §1–6、附录 A.1–A.10，核查摘要、实验、表格、图注、公式和评价口径；未运行模型。
- **通读：** 已完成
- **项目主页：** [SilHand](https://silhand26.github.io/)
- **代码：** [SilHand](https://github.com/leiyaocui/SilHand)
- **对应节点：** [SilHand](../../wiki/entities/paper-silhand.md)

## 原文核对笔记

- §3：以已标定 mask 和射线特征代替 RGB 特征。先估计世界系关键点和刚体手腕位姿，再在规范坐标中估计姿态/形状。
- §3.6 / A.3：合成几何监督、真实相机参数及经验形状先验，扰动仅作用输入；100 万优化步，单 RTX 5090。
- §4 / A.1：表 1 49.2–63.4% 指 Clean 协议的 MPVPE 相对降低。表 2 是独立真实图像观察一致性评价，不同证据不能混用。
- A.2 / A.4：体素网格、姿态查询解码、掌部对齐及形状投影的实现；消融比较 3D 表示、姿态分解与注意力。
- A.5–A.10：视觉 hull 基线固定真实全局位姿及形状，排除 44 个空 hull；真实图像留出视角、PALM 扫描、掩码歧义、扰动标定和相机误差分别评估。相似掩码不能唯一确定姿态。

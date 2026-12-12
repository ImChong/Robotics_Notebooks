# Single-to-Dual-View Adaptation for Egocentric 3D Hand Pose Estimation

- **通读：** 已完成
- **作者：** Ruicong Liu、Takehiko Ohkawa、Mingfang Zhang、Yoichi Sato（东京大学）；CVPR 2024。
- **原文：** [CVPR 正文 PDF](https://openaccess.thecvf.com/content/CVPR2024/papers/Liu_Single-to-Dual-View_Adaptation_for_Egocentric_3D_Hand_Pose_Estimation_CVPR_2024_paper.pdf)，10 页，SHA-256 `7459bbed44272b3e8210e3f702b52a7020d8ef78eeb9954c1358e95c3c4b6891`；[作者预印本](https://arxiv.org/abs/2403.04381)。
- **核对范围：** §1–6、图 1–9、表 1–5。表 2 的同域六对均值、表 3 的源域无关设置及两种误差口径分别摘记。图 7 的样本量与图 8 的误差分层是实验分析，不是保证或在线阈值。
- **源码：** [ut-vision/S2DHand](https://github.com/ut-vision/S2DHand/tree/1eea91c669ca11f8425632381824f422b6542ba6)，CC BY-NC 4.0。核查 `run.sh`、`adapt_detnet_dual.py` 和 `calc_metrics.py`，区分适配、日志与离线误差，未运行。作者 README 给出外置模型与数据的准备说明。
- **索引：** [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision)，218/249，仅作阅读导航。

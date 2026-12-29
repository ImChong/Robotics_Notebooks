# RoboLive: Real-Time Robot Manipulation with Vision Language Models through Latent Grounding

- **类型：** paper
- **作者或维护者：** Bingxuan Li、Yizhuo Wu、Siqi Song、Rui Yang、Tong Zhang、Huan Zhang
- **机构：** 伊利诺伊大学厄巴纳-香槟分校（UIUC）
- **核对范围：** 2026-12-29 复核 arXiv v1 PDF 共 13 页全文、§§1–5、图 1–7、表 1–6、参考文献；无独立附录。项目页及已发布代码另见归档。
- **通读：** 已完成
- **原文：** [摘要](https://arxiv.org/abs/2612.15093v1) · [PDF](https://arxiv.org/pdf/2612.15093v1) · [HTML](https://arxiv.org/html/2612.15093v1)
- **项目页：** https://robolive-latent2target.github.io/
- **代码：** https://github.com/robolive-latent2target/RoboLive
- **映射：** [论文详情](../../wiki/entities/paper-robolive-latent2target.md) · [项目页](../sites/robolive-latent2target.md) · [实现](../repos/robolive-latent2target.md)

## 核心摘录（归纳）

1. §3：事件编排（最多 5 块/80 token）、连续动作条件定位（末 8 prompt 位置、12 全注意力层、24 heads）、0.22M 卷积探针和 20 Hz 共享状态伺服。探针由仿真三维标签投影监督，不是动作示范训练。对 wiki 的映射：[核心原理](../../wiki/entities/paper-robolive-latent2target.md#核心原理)。
2. 表 2–5：LIBERO-PRO 20 s 69%、500 s 84.1%，中位成功耗时 11.7 s；300 帧定位 21 mm、90% <4 cm、0.19 s vs 3.3 s 文本框；动态任务 32.3%，1 Hz/去 tracker/SAM 3 为 19.4/15.3/11.4%。对 wiki 的映射：[评测与证据](../../wiki/entities/paper-robolive-latent2target.md#评测与证据)。
3. §4.6–4.7：RoboLab 6/8；xArm6 5×5 任务 24/25，MotorMind 25/25 但显著更慢。作者真机报告不等于通用安全或成功率提升。对 wiki 的映射：[局限与风险](../../wiki/entities/paper-robolive-latent2target.md#局限与风险)。

发布后复核：正式实现已经公开（非旧静态站仓），README 另披露已发布探针训练数据的覆盖与原始论文的种子描述不同，详见代码归档。

# SpatialDex: Reconstruction-Augmented Visuomotor Pre-Training of 3D-Grounded Bimanual Dexterity from RGB-Only Human Videos

- **作者与机构：** Xingyi He、Zhiwen Qiu、Adhitya Polavaram、Yunhao Cao、Cory Fan、Julius Samwer、Saleh Kalantari、Kuan Fang；论文列全体作者为 Cornell University。前四位共同贡献。
- **版本：** 2026-10-21，arXiv:2610.29716v1。
- **原文：** [摘要](https://arxiv.org/abs/2610.29716v1) · [PDF](https://arxiv.org/pdf/2610.29716v1) · [HTML](https://arxiv.org/html/2610.29716v1)。
- **项目与官方产物：** [项目页及真机演示](https://spatial-dex.github.io/) · [官方代码固定提交](https://github.com/grillab/SpatialDex/tree/d8355fd458690055448c295cd9452a8668914b10) · [数据卡](https://huggingface.co/datasets/grillab/spatialdex) · [权重入口](https://github.com/grillab/SpatialDex/blob/d8355fd458690055448c295cd9452a8668914b10/README.md#datasets-and-checkpoints)。
- **通读：** 已完成
- **核对范围：** 2026-12-06 通读 9 页 PDF，正文 I–V、图 1–5、表 I–III 与结尾局限；核对公开代码的 Wuji–Tianji 评测、数据格式、授权及模型访问入口。
- **历史选录：** [周报归档](../blogs/wechat_senlanke_weekly_manipulation_2026-10-19_23.md)，保留早期阅读路径；作者论文和官方发布为事实依据。
- **对应节点：** [SpatialDex](../../wiki/entities/paper-reconstruction-augmented-bimanual-pretraining-rgb-human-video.md)。

论文以约 100 万 RGB 人类视频片段预训练，发布的数据卡列出 1,155,175 段及 31,740,090 帧重建产物，两者不是同一计数。真机仍需先用目标构型示范微调，并使用传感器深度。数据门控且不含原始 RGB；许可详见官方数据卡与仓库 NOTICE。

# TOUCH: Text-Guided Controllable Generation of Free-Form Hand-Object Interactions

- **作者：** Guangyi Han、Wei Zhai、Yuhang Yang、Yang Cao、Zheng-Jun Zha，中国科学技术大学。
- **文献：** [ICLR 2026 会议全文](https://proceedings.iclr.cc/paper_files/paper/2026/file/7fe3170d88a8310ca86df2843f54236c-Paper-Conference.pdf)；[OpenReview](https://openreview.net/forum?id=4VW9HVCRw0)；[arXiv:2510.14874](https://arxiv.org/abs/2510.14874)；[作者项目](https://guangyid.github.io/hoi123touch/)。
- **通读：** 已完成
- **核对范围：** ICLR 会议 PDF 26 页，摘要、§1–7、参考文献、附录 A.1–A.4（数据筛选和接触图、失败类型、模型和实验细节）；SHA256 `0e4e10ae19e3ec80e409b6f09f5ef7c188694859d0ae71edbf227a5dfe6aef8a`。会议摘要 610 个物体类别、表 8 的 WildO2 行 403 个，不混写成已核实统一数字。表 1 Text2HOI 是改为单帧后再提供优化步骤的对照；表 2 去掉精修后穿透更低可由手偏离解释，不能独立评价接触质量。
- **源码：** [TOUCH_release c4d54f4](https://github.com/guangyid/TOUCH_release/tree/c4d54f4445c56cc652e58cbd5215eb94b749c09b)，MIT，静态核对 README、文件清单和 `vis_render.py` 的 `main → render_single_data → PNG/OBJ`，外部 WildO2 与 MANO 单独取得，未见训练/推断入口或权重，未运行。
- **沉淀到 wiki：** [TOUCH](../../wiki/entities/paper-sa-ego-027-touch-text-guided-controllable-generation-of-fre.md)（原策展索引 027/249）。

# PhysWord（arXiv:2610.26854）

> 来源归档（paper）

- **标题：** Physical Words: A Vocabulary for Structuring Latent Reasoning in Robot Manipulation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.26854>
- **PDF：** <https://arxiv.org/pdf/2610.26854>
- **作者：** Jiaming Liu, Xinghao Zhu, Yiming Zhang, Shanghang Zhang, Yinxi Wang, Yichu Yang, Zhuoyang Liu, Dantong Niu, Soha Pouya, Juekun Li, Yan Chang
- **arXiv 评论栏：** （无）
- **项目页：** <https://nvidia-isaac.github.io/video_to_data/physicalword/>（[项目页归档](../sites/physword.md)）
- **机构：** NVIDIA、北京大学、加州大学伯克利分校
- **入库日期：** 2026-10-26
- **一句话说明：** 物理词汇：用于组织机器人操作潜在推理的词汇体系。

- **核对范围：** arXiv v1 PDF 24 页，SHA-256 `3b6ff590e08d1d468e52460bf315bf4e6987502368a2b29b7f3cf6bd0fb6d4ca`；§1–5、附录 A–G，核对方法、数据、仿真协议、真机设置、额外消融、失败、运行时延与成功判据。
- **通读：** 已完成

## 核对要点

- §3：用 16 个原子动作标签锚定视觉／触觉隐藏状态；词标签预测与未来感知 latent 直接对齐。未来真实观测只作训练目标；词按时间块自回归，动作使用 flow matching。
- §4 表 1：UniVTAC 90.3%（每任务独立模型），LIBERO-Long 99.6%（同一联合模型）。正文对 UniVTAC 说明 PhysWord-feedback 89.0%。
- 表 2：四项真机平均 71.7%；两项任务在未见背景、物件及位置下为 63.3%。表 9 的长程延伸和表 10 的触觉反馈各有独立协议。
- 附录 A 合计 7,400+ 小时；附录 F 的 H100 batch=1 推理延迟不是传感器到执行器周期。附录 E 示例显示纸滑落和手指闭合不足仍可失败。
- 2026-12-05 复核 [NVIDIA 项目页](https://nvidia-isaac.github.io/video_to_data/physicalword/)，仍显示 Code coming soon；未确认可运行代码、权重或完整训练包。未复跑实验。

[详情节点](../../wiki/entities/paper-physical-words-latent-reasoning-manipulation.md)。

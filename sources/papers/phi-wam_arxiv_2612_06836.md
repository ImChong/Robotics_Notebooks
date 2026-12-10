# Φ-WAM: A Latent World Action Model Conditioned on Control-Relevant Transitions for Vision-Language Manipulation

- **作者：** Shuaiyang Xie、Jingyi Zhang、Yuxi Wang、He Guan、Xiuze Xia、Mingren Jia、Junyu Dong。
- **机构：** 中国海洋大学、中国科学技术大学、five-ages。
- **版本：** 2026-12-04，arXiv:2612.06836v1（cs.RO）。
- **原文：** [arXiv](https://arxiv.org/abs/2612.06836v1) · [全文](https://arxiv.org/html/2612.06836v1) · [PDF](https://arxiv.org/pdf/2612.06836v1)。
- **项目：** [作者项目页](https://phi-wam.netlify.app/)；查阅时标注代码预计 2026 年 12 月中旬公布，未提供可运行源码或权重入口。
- **核对范围：** v1 正文 §1–5、方法图及式 1–6、仿真与真机评测协议、消融及作者项目页。正文提及补充材料，公开 HTML 未列单独补充下载入口。
- **通读：** 已完成

## 核对与取舍

- 预测下一动作块末端的表征；离散转移码用来限定未来预测，并非执行器命令。
- 门控监督比较同一个冻结模型在教师码和学生码条件下的预测。教师码训练时可读成对观测；门值并非成功概率。
- LIBERO-Plus Long 比较使用匹配的第三人称视角；真机各方法每任务以 50 条遥操作示范微调，30 次试验计成绩。

## 对 wiki 的映射

- [Φ-WAM 论文详情](../../wiki/entities/paper-phi-wam.md)

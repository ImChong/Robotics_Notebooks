# Grounded Question-Answering in Long Egocentric Videos
- **核对范围：** v4 正文 §§1–5 与附录 A–E：核对共享编码器、双输出、EgoTimeQA 合成、CloseQA 过滤、表 5/6 及单时间窗限制。静态阅读代码仓固定提交 `6b7abd5349bf76b759fb64ae1f818e26d23b0f1e` 的 [评测脚本](https://github.com/Becomebright/GroundVQA/blob/6b7abd5349bf76b759fb64ae1f818e26d23b0f1e/scripts/evaluate_groundvqa_b-qaego4d_egotimeqa.sh)、[Hydra 入口](https://github.com/Becomebright/GroundVQA/blob/6b7abd5349bf76b759fb64ae1f818e26d23b0f1e/run.py)、[验证分支](https://github.com/Becomebright/GroundVQA/blob/6b7abd5349bf76b759fb64ae1f818e26d23b0f1e/model/ours/lightning_module.py) 与 [双头生成](https://github.com/Becomebright/GroundVQA/blob/6b7abd5349bf76b759fb64ae1f818e26d23b0f1e/model/ours/model.py)。未下载权重、运行模型或复现实验。
- **通读：** 已完成

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision)
- **分组：** 293 Procedural Question Answering
- **编号：** 142/249
- **入库日期：** 2026-08-10
- **arXiv：** <https://arxiv.org/abs/2312.06505v4>
- **出处：** CVPR 2024
- **论文：** [作者原文 HTML](https://arxiv.org/html/2312.06505v4) · [PDF](https://arxiv.org/pdf/2312.06505v4)
- **代码：** <https://github.com/Becomebright/GroundVQA>

- **Highlights（清单）：** Grounded QA framework for long egocentric procedural videos
- **沉淀到 wiki：** [`wiki/entities/paper-sa-ego-142-grounded-question-answering-in-long-egocentric-v.md`](../../wiki/entities/paper-sa-ego-142-grounded-question-answering-in-long-egocentric-v.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 保留目录索引；全文核查以上述原文为准，不转存正文 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-ego-142-grounded-question-answering-in-long-egocentric-v.md`](../../wiki/entities/paper-sa-ego-142-grounded-question-answering-in-long-egocentric-v.md)
- 列表实体：[`wiki/entities/awesome-egocentric-vision.md`](../../wiki/entities/awesome-egocentric-vision.md)

## 关键边界

- 论文表 5 的 GroundVQA_B 得分是 ROUGE 30.4 与 CloseQA 50.2±0.5%；表 6 的 Mean R@1 19.31 才是三任务联合模型。Mean R@1 22.15 属只做 VLG 的专用变体，指标是 IoU 0.3/0.5 的 Recall@1 平均，而非回答正确率。
- 公开代码示例运行的是预提取特征与指定检查点的离线评测。定位头和语言解码器各自读取共享编码，不能把其描述为先用预测窗口裁剪后重新问答。

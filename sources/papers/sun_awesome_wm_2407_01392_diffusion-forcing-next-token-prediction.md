# Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 42 Visual / Video World Models
- **编号：** 075/571
- **入库日期：** 2026-08-10
- **arXiv：** 2407.01392
- **出处：** arXiv 2024
- **论文：** <https://arxiv.org/abs/2407.01392>
- **代码：** 未在清单中标注
- **项目页：** <https://boyuan.space/diffusion-forcing>
- **Highlights（清单）：** Unifies next-token prediction and full-sequence diffusion.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2407-01392-diffusion-forcing-next-token-prediction-meets-fu.md`](../../wiki/entities/paper-sa-2407-01392-diffusion-forcing-next-token-prediction-meets-fu.md)

---

- **核对范围：** 2026-12-08，通读 arXiv:2407.01392v4 正文及附录 A–F，含部分加噪序列 ELBO、采样日程、数据集与补充结果。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2407-01392-diffusion-forcing-next-token-prediction-meets-fu.md`](../../wiki/entities/paper-sa-2407-01392-diffusion-forcing-next-token-prediction-meets-fu.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　每个时间 token 单独采噪声强度，循环隐状态同时读取带噪历史和当前 token。金字塔日程让远未来较晚确定，可对多条未来求蒙特卡洛引导梯度；回馈含轻噪历史减缓长序列漂移。
- **评测**　附录时序表以五个种子计算 CRPSsum，Taxi 为 0.075±0.002，Wikipedia 为 0.085±0.007；模型能长于训练窗口 rollout，论文给出的 180 帧可视化并不代表无限长稳定。
- **适用范围**　附录 A 的任意噪声子序列结论依赖模型 Markov 条件与表达能力。真实交换水果使用 150 条示教，主要失败是忽略随机物体位置；论文实验用 RNN，Transformer 是扩展讨论。

- [论文页面](https://arxiv.org/abs/2407.01392v4)
- [论文 PDF](https://arxiv.org/pdf/2407.01392v4)

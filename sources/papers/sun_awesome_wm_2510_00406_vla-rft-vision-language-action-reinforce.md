# VLA-RFT: Vision-Language-Action Reinforcement Fine-tuning with Verified Rewards in World Simulators

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 63 World Models for VLA Training & Evaluation Combining Paradigms
- **编号：** 228/571
- **入库日期：** 2026-08-10
- **arXiv：** 2510.00406
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2510.00406>
- **代码：** 未在清单中标注

- **Highlights（清单）：** VLA reinforcement fine-tuning with verified rewards in world simulators.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2510-00406-vla-rft-vision-language-action-reinforcement-fin.md`](../../wiki/entities/paper-sa-2510-00406-vla-rft-vision-language-action-reinforcement-fin.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2510.00406v1 正文 §1–5 与附录 A.1–A.4，含 Algorithm 1、Tables 1–10。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2510-00406-vla-rft-vision-language-action-reinforcement-fin.md`](../../wiki/entities/paper-sa-2510-00406-vla-rft-vision-language-action-reinforcement-fin.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　离线预训练动作条件视频模型和 VLA。RFT 冻结世界模型和 VLM，在 flow 动作头上加入 Sigma Net，用多条 rollout 的组内奖励更新策略。选用同一世界模型生成策略与专家的参考视频，降低真实帧与生成帧之间的外观偏差。
- **评测**　以 Tables 2 和 4 为准，LIBERO 标准平均为 86.6%→91.1%，提升 4.5 个百分点。仅动作距离奖励和生成帧对实拍帧的奖励分别为 87.7% 与 87.1%。
- **适用范围**　§4.3 正文的 91.3% 与表不一致，按表记录。奖励仍衡量与离线示范的相似性，结果来自 LIBERO，未建立真机或超越专家的证据。

- [论文页面](https://arxiv.org/abs/2510.00406v1)
- [论文 PDF](https://arxiv.org/pdf/2510.00406v1)

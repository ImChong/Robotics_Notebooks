# GigaWorld-Policy-0.5: A Faster and Stronger WAM Empowered by AutoResearch

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 62 Joint WAM & Unified VLA-World Models
- **编号：** 195/571
- **入库日期：** 2026-08-10
- **arXiv：** 2607.13960
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2607.13960>
- **代码：** <https://github.com/open-gigaai/giga-world-policy>
- **项目页：** <https://open-gigaai.github.io/giga-world-policy/>
- **Highlights（清单）：** Faster and stronger WAM with a mixture-of-experts transformer architecture, achieving 85ms inference latency on RTX 4090.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2607-13960-gigaworld-policy-0-5-a-faster-and-stronger-wam-e.md`](../../wiki/entities/paper-sa-2607-13960-gigaworld-policy-0-5-a-faster-and-stronger-wam-e.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2607.13960v3 正文 §1–5，含 Fig. 2、5、6 与 Tables 1–5。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2607-13960-gigaworld-policy-0-5-a-faster-and-stronger-wam-e.md`](../../wiki/entities/paper-sa-2607-13960-gigaworld-policy-0-5-a-faster-and-stronger-wam-e.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　视觉专家从 GigaWorld-1 初始化，动作专家沿用可兼容的视觉权重。混合 AC-WM/WAM 预训练保留动作到视觉的因果约束，部署结合 KV 缓存和 C++，只解码动作。
- **评测**　Table 4 中 RTX 4090 的 110 ms 来自默认推理路径，85 ms 对应 C++ 部署。PiPER 实机的分阶段取放得分为 0.85，两项列出的长程任务均为 0.80，二者采用不同成功判据。
- **适用范围**　超参数搜索以取水果的验证动作 MSE 选型。正文称报告三项长程任务，Table 3 列出加热与摆餐具两项，本页按表中两项解读。

- [论文页面](https://arxiv.org/abs/2607.13960v3)
- [论文 PDF](https://arxiv.org/pdf/2607.13960v3)

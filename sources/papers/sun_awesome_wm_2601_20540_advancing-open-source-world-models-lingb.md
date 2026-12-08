# Advancing Open-source World Models (LingBot-World)

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 42 Visual / Video World Models
- **编号：** 071/571
- **入库日期：** 2026-08-10
- **arXiv：** 2601.20540
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2601.20540>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Open-sourced world simulator stemming from video generation with high fidelity and robust dynamics.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2601-20540-advancing-open-source-world-models-lingbot-world.md`](../../wiki/entities/paper-sa-2601-20540-advancing-open-source-world-models-lingbot-world.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2601.20540v1 正文 §1–7，含数据/中训/后训练、Tables 1–2 和应用限制。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2601-20540-advancing-open-source-world-models-lingbot-world.md`](../../wiki/entities/paper-sa-2601-20540-advancing-open-source-world-models-lingbot-world.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　Base 用各自处理不同噪声阶段的两路去噪专家；Fast 从高噪声专家初始化，以块因果注意力与 KV 缓存做流式生成，再做自 rollout 的少步分布匹配蒸馏及对抗训练。
- **评测**　VBench 用 100 条超过 30 秒的生成片段；动态程度 0.8857、总一致性 0.2178。Fast 的 480p 16 FPS 在一个 GPU 节点测得，十分钟序列和目标离开视野 60 秒后重现为论文定性示例。
- **适用范围**　记忆来自上下文窗口，长序列会漂移。动作主要覆盖导航及基本移动，细粒度物体交互与多主体视角未验证。

- [论文页面](https://arxiv.org/abs/2601.20540v1)
- [论文 PDF](https://arxiv.org/pdf/2601.20540v1)

# Unsupervised pixel-level domain adaptation with generative adversarial networks

> 来源归档（LongchaoDa AwesomeSim2Real 策展索引级）

- **列表：** [AwesomeSim2Real](https://github.com/LongchaoDa/AwesomeSim2Real)
- **分组：** Observation / Domain Adaptation
- **编号：** 040/139
- **入库日期：** 2026-09-18
- **arXiv：** （无 / 非 arXiv）
- **出处：** CVPR
- **论文：** <https://ieeexplore.ieee.org/document/8099501>
- **代码：** 未在清单中标注
- **Highlights（清单）：** LongchaoDa AwesomeSim2Real 收录；分组 Observation / Domain Adaptation。 本页为策展索引级节点，细节以原文为准。
- **沉淀到 wiki：** [`wiki/entities/paper-as-040-unsupervised-pixel-level-domain-adaptation-with.md`](../../wiki/entities/paper-as-040-unsupervised-pixel-level-domain-adaptation-with.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:1612.05424v2 正文与文末补充材料 A–D，含 MNIST-M、USPS、LineMod 架构与 Tables 1–6。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-as-040-unsupervised-pixel-level-domain-adaptation-with.md`](../../wiki/entities/paper-as-040-unsupervised-pixel-level-domain-adaptation-with.md)
- 列表实体：[`wiki/entities/awesome-sim2real.md`](../../wiki/entities/awesome-sim2real.md)

## 本批核对

- **机制**　生成器以源图和噪声生成目标风格图，判别器使用无标签目标图；任务监督依赖源标签，LineMod 的掩码内容损失保留前景语义。补充材料列出各数据集训练权重，USPS 和 MNIST-M 不使用相似性损失。
- **评测**　合成裁剪 LineMod 到真实裁剪 LineMod 的 PixelDA 分类 99.98%，平均角误差 23.5°，纯目标监督角误差 6.47°。只用六类来训练生成器时，五类未见对象测试分类 98.98%，但分类器用完整源域生成数据来训练。
- **适用范围**　Table 5 的内容约束降低了分类方差，角度误差方差在对应两组由 3.24 变为 6.97。附录的 K80 单例 30 ms 只测像素域转换。

- [论文页面](https://arxiv.org/abs/1612.05424v2)
- [论文 PDF](https://arxiv.org/pdf/1612.05424v2)

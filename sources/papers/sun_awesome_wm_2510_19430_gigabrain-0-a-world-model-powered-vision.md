# GigaBrain-0: A World Model-Powered Vision-Language-Action Model

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 63 World Models for VLA Training & Evaluation Combining Paradigms
- **编号：** 221/571
- **入库日期：** 2026-08-10
- **arXiv：** 2510.19430
- **出处：** arXiv 2025
- **论文：** <https://arxiv.org/abs/2510.19430>
- **代码：** 未在清单中标注
- **项目页：** <https://gigabrain0.github.io/>
- **Highlights（清单）：** World model-powered VLA.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2510-19430-gigabrain-0-a-world-model-powered-vision-languag.md`](../../wiki/entities/paper-sa-2510-19430-gigabrain-0-a-world-model-powered-vision-languag.md)

---

- **核对范围：** 2026-12-07，通读 arXiv:2510.19430v3 正文 §1–6，含数据管线、六项真机任务、泛化和边缘部署。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2510-19430-gigabrain-0-a-world-model-powered-vision-languag.md`](../../wiki/entities/paper-sa-2510-19430-gigabrain-0-a-world-model-powered-vision-languag.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　PaliGemma2 视觉语言专家配 flow matching 动作 DiT，深度通道零初始化并训练时随机移除。GRU 输出 10 个投影轨迹点，子目标和离散动作作为独立监督。GigaWorld 生成数据经视觉与物理合理性检查后混合。
- **评测**　Jetson AGX Orin 上 Small 402M 与 π0 3.2B 在同一 G1 清桌测试均为 80%，前者 0.13 秒、1.9 GB，后者 1.28 秒、17.5 GB。泛化实验分别改变服装外观、摆放或视点。
- **适用范围**　上述时延专属 Small 与该硬件。正文给出五类生成数据思路，但把完整世界模型训练配置留给 GigaWorld 的独立报告。

- [论文页面](https://arxiv.org/abs/2510.19430v3)
- [论文 PDF](https://arxiv.org/pdf/2510.19430v3)

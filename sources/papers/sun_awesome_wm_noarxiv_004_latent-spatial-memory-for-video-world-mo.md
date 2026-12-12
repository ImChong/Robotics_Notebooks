# Latent Spatial Memory for Video World Models (Mirage)

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 101 Memory Mechanisms
- **编号：** 004/571
- **入库日期：** 2026-08-10
- **arXiv：** （无 / 非 arXiv）
- **出处：** arXiv 2026
- **论文：** <https://github.com/microsoft/LatentSpatialMemory>
- **代码：** 未在清单中标注

- **Highlights（清单）：** Stores persistent 3D scene content directly as latent tokens, avoiding repeated RGB rendering, and updates caches during generation.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-wm-004-latent-spatial-memory-for-video-world-models-mir.md`](../../wiki/entities/paper-sa-wm-004-latent-spatial-memory-for-video-world-models-mir.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-wm-004-latent-spatial-memory-for-video-world-models-mir.md`](../../wiki/entities/paper-sa-wm-004-latent-spatial-memory-for-video-world-models-mir.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 固定原文复核 · 2026-12-12

- **原文：** <https://arxiv.org/pdf/2606.09828v2>
- **核对范围：** 全文及 WorldScore、RealEstate10K、消融和深度来源敏感性表。
- **通读：** 已完成

- **结果边界：** WorldScore 表 1 的 70.36 是静态 73.60 与动态 67.11 的平均，不是单帧准确率；表 2 的闭环重访与单次新视角合成也分别算分。
- **复核注意：** 滤除动态区域意味着不会跨生成块持久维护移动对象的状态，不应外推到持续动态场景或机器人控制。

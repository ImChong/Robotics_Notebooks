# World Labs（worldlabs.ai）

> 来源归档（ingest 关联资料）

- **标题：** World Labs
- **类型：** site / company / research product
- **官方入口：** <https://www.worldlabs.ai/>
- **核对范围：** 2026-12-05 官网首页及 About 正文，Atlas 产品页与官方产品和渲染器入口；表中较早的品牌材料为历史记录。
- **通读：** 已完成
- **入库日期：** 2026-05-16
- **一句话说明：** 自称「空间智能（spatial intelligence）」公司与前沿 **世界模型** 研发方；公开叙事强调模型可 **感知、生成、推理并与 3D 世界交互**，覆盖叙事、设计到仿真类用例；首款面向创作者的产品为 **Marble**（浏览器内生成可漫游、可编辑的持久 3D 世界），并维护开源 **Spark** 3D Gaussian Splatting（3DGS）Web 渲染器（THREE.js + WebGL2）。
- **与本次 ingest 的关系：** 作为 [`wiki/entities/world-labs.md`](../../wiki/entities/world-labs.md) 的原始资料锚点；与仓库内 [生成式世界模型](../../wiki/methods/generative-world-models.md)、[GS-Playground](../../wiki/entities/gs-playground.md) 等主题相邻（三维世界表征与 3DGS 管线），但 **Marble 侧重生成式 3D 内容与交互编辑**，不等同于具身论文里常见的「像素视频世界模型」定义。

## 官方站点与产品入口（检索自 2026-05-16 公开页面）

| 资源 | URL | 备注 |
|------|-----|------|
| 首页 | <https://www.worldlabs.ai/> | 品牌叙事、Marble / Marble Labs / 博客入口 |
| About | <https://www.worldlabs.ai/about> | 团队与投资方概述；创始人公开表述为 Fei-Fei Li、Justin Johnson、Christoph Lassner、Ben Mildenhall |
| Marble（产品） | <https://marble.worldlabs.ai/> | 创作者前端；归档见 [marble-worldlabs-ai.md](./marble-worldlabs-ai.md) |
| Marble 文档 | <https://docs.worldlabs.ai/> | 模型档位、导出规格、World API；归档见 [worldlabs-docs.md](./worldlabs-docs.md) |
| Marble Labs | <https://www.worldlabs.ai/labs> | Showcase / Case studies / 教程与文档聚合 |
| Spark（开源 3DGS 渲染） | <https://sparkjs.dev/> | 官方文档与示例；博客说明与 Marble 同期研发 |

## 博客与深度稿（节选主题，便于 wiki 溯源）

| 文章 | URL | 技术要点（归纳） |
|------|-----|------------------|
| 世界模型功能分类 | <https://www.worldlabs.ai/blog/taxonomy-of-world-models> | 已深度归档 → [worldlabs_functional_taxonomy_world_models.md](../blogs/worldlabs_functional_taxonomy_world_models.md)；wiki：[functional-taxonomy-world-models.md](../../wiki/concepts/functional-taxonomy-world-models.md)。Substack 镜像：<https://drfeifei.substack.com/p/a-functional-taxonomy-of-world-models> |
| Marble：多模态世界模型 GA | <https://www.worldlabs.ai/blog/marble-world-model> | 已深度归档 → [worldlabs_marble_world_model.md](../blogs/worldlabs_marble_world_model.md)；wiki：[marble-world-model.md](../../wiki/entities/marble-world-model.md) |
| Spark 2.0：流式 3DGS 世界 | <https://www.worldlabs.ai/blog/spark-2.0> | 已深度归档 → [worldlabs_spark_2_0_streaming_3dgs.md](../blogs/worldlabs_spark_2_0_streaming_3dgs.md)；wiki：[spark-3dgs-renderer.md](../../wiki/entities/spark-3dgs-renderer.md) |
| Atlas：空间智能世界模型 | <https://www.worldlabs.ai/blog/atlas> | 已深度归档 → [worldlabs_atlas_omni_world_model.md](../blogs/worldlabs_atlas_omni_world_model.md)；wiki：[atlas-world-model.md](../../wiki/entities/atlas-world-model.md) |
| 3D as code | <https://www.worldlabs.ai/blog/3d-as-code> | 将 3D 视作人类与 AI 协同编辑、模拟与共享空间的通用媒介的叙事稿 |
| Funding 2026 | <https://www.worldlabs.ai/blog/funding-2026> | 2026 年融资与公司愿景更新（定量条款以官方披露为准） |

## 对 wiki 的映射

- [`wiki/concepts/functional-taxonomy-world-models.md`](../../wiki/concepts/functional-taxonomy-world-models.md) — Renderer / Simulator / Planner 功能分类。
- [`wiki/entities/paper-sa-2607-06401-a-definition-and-roadmap-for-world-models.md`](../../wiki/entities/paper-sa-2607-06401-a-definition-and-roadmap-for-world-models.md) — 上海人工智能实验室对功能分类的二维扩展。
- [`wiki/entities/world-labs.md`](../../wiki/entities/world-labs.md) — 公司定位、Marble / Spark / Marble Labs 与和「生成式世界模型」「3DGS 仿真」知识节点的关系。
- [`wiki/entities/marble-world-model.md`](../../wiki/entities/marble-world-model.md) — Marble 产品、文档门禁与开源边界。
- [`wiki/entities/atlas-world-model.md`](../../wiki/entities/atlas-world-model.md) — Atlas omni 世界模型（相机可控生成、稀疏重建、Real-to-Sim）。
- [`wiki/entities/spark-3dgs-renderer.md`](../../wiki/entities/spark-3dgs-renderer.md) — Spark 2.0 技术消化页。

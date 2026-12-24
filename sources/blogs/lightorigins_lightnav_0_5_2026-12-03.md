# LightNav-0.5: Scaling Real2Sim2Real with Code as World, Toward General Navigation in the Wild

- **团队：** 亮源新创（Light Origins），2026-12-03。
- **原文：** [官方英文技术发布全文](https://www.lightorigins.com/en/blog/lightnav-0.5) · [官方中文页](https://www.lightorigins.com/zh/blog/lightnav-0.5)。
- **代码：** [官方仓库归档](../repos/lightnav-0-5.md)。
- **权重：** [官方模型归档](../models/lightnav-0-5.md)。
- **核对范围：** 通读英文发布全文与图 1–15 的说明、图表数值和发布区；核对仓库、公开权重清单及配置。未独立重跑官方指标；2026-12-24 复核：已找到明确对应的后训练技术报告 [ConfluxNav](../papers/confluxnav_arxiv_2612_34907.md)，项目页将其直接关联本发布。
- **通读：** 已完成

## 核心提炼

1. Light World Engine 按参数化布局、资产和渲染条件生成场景，标签、路线与指令来自同一场景几何；继续使用真实参照与扫描重建，并非完全舍弃衍生自现实的信息。
2. 图 2 是单独的监督微调规模实验，不是最终模型图表。图 5–6 才讨论扩大在线强化学习环境的收益。
3. 图 7–9 区分自建评测、修订过的 INSIGHT-Bench v2 与公共评测；公共榜单的最高成功率多对应全景输入。
4. 图 10–15 区分真机展示、外部地图提供文字路线、不同视角下的仿真展示和加入航空数据后的专门版本，不能合并为一个真机成功率。

## 对 Wiki 的映射

- [LightNav-0.5](../../wiki/entities/lightnav-0-5.md)；独立于 [LightNav-0 论文](../../wiki/entities/paper-lightnav-0.md)，后者的 arXiv 不属于 0.5。

# GALA（arXiv:2609.21948）

- **核对范围：** arXiv:2609.21948v1 正文 §I–V、表 I–V，并检查作者给出的 GALA 项目页入口；正文提及另发附录，不能把正文表格当成源码。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** GALA: Geometry-Aware Latent Action Modeling for Vision-Language-Action Model Pretraining across Embodiments
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.21948>
- **PDF：** <https://arxiv.org/pdf/2609.21948>
- **项目页：** https://puzhenyuan.github.io/GALA-website/
- **入库日期：** 2026-09-21
- **一句话说明：** UEMR 把 3D 末端几何运动纳入 latent action 预训练；RoboCasa-GR1 68.3%、真机四任务平均 75.5%，移除 UEMR 后真机降至 68.5%。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-21）
- 项目页/arXiv 截至入库日的可运行代码链接核查结论见上。

## 核心摘录

1. **策展档位：** 跟进（[具身小站 10 篇盘点](../blogs/wechat_embodied_station_contact_rich_sim_10_papers_2026-09-21.md)）
2. **机构：** 清华大学；上海期智研究院
3. **导读要点：** 跨形态 VLA 预训练时图像 latent 常丢手指/夹爪细粒度几何；GALA 用 UEMR 对齐几何与场景动态。

## 对 wiki 的映射

- [paper-gala](../../wiki/entities/paper-gala.md)
- [10 篇技术地图](../../wiki/overview/contact-rich-sim-10-papers-technology-map.md)

## 本轮原文复核

表 III 是仅 GR-1 数据的受控比较；表 IV 是加入多本体后；表 V 同量真机训练数据比较。三表分母和任务协议不同。

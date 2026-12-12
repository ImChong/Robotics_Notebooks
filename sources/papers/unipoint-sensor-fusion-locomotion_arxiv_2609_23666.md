# UniPoint（arXiv:2609.23666）

- **核对范围：** [arXiv 2609.23666v1 PDF](https://arxiv.org/pdf/2609.23666v1)，共 8 页；核对§I–V、表 I–VI、图 1–6 和参考文献。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** UniPoint: Unified Point-Level Sensor Fusion for Humanoid Locomotion Across Challenging Terrains
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.23666>
- **PDF：** <https://arxiv.org/pdf/2609.23666>
- **入库日期：** 2026-09-28
- **一句话说明：** 360° LiDAR + 双深度→机身点集体素 token；线性自注意力+本体查询；传感退化注入训练单一全地形策略。

## 开源状态

- **待发布**（步骤 2.5 核查，2026-09-28）

## 核心摘录

1. **策展来源：** [senlanke 周更](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-09-21_25.md)
2. **机制：** Unified point tokens; linear self-attn + proprio cross-attn; sensor dropout.

**对 wiki 的映射**

- [paper-unipoint-sensor-fusion-locomotion](../../wiki/entities/paper-unipoint-sensor-fusion-locomotion.md)

## 复核补记 · 2026-12-12

- §IV 模拟点丢失 25% 时 UniPoint 仍为 81%；足底扫描去除后石块踏点约 79%→68%。表 VI 单独报告实机各配置每项 20 次，不应用消融仿真百分比替代。
- 跨传感器点融合先对齐时间和机器人坐标系，再用相同训练与检测协议对比深度、LiDAR、足底扫描；0.1 m token 网格是小结构分辨率与机载延迟间的折中。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-unipoint-sensor-fusion-locomotion.md)。

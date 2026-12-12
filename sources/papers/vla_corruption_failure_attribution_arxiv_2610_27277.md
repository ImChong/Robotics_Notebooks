# VLA Corruption Failure Attribution（arXiv:2610.27277）

- **原文版本：** [arXiv:2610.27277v1 PDF](https://arxiv.org/pdf/2610.27277v1)
- **核对范围：** 8 页原文；重点 正文方法与实验、表 I–IV、图 5–7 及结论。
- **通读：** 已完成

**复核要点：** 合并扰动时，反事实归因 MAE 对 OpenVLA / π0.5 分别为 0.101 / 0.064；识别某个扰动存在不等同于知道清除它会使失败风险下降多少。

> 来源归档（paper）

- **标题：** What Would Removing This Corruption Change? Failure Attribution for Vision-Language-Action Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.27277>
- **PDF：** <https://arxiv.org/pdf/2610.27277>
- **项目页：** <https://vla-attribute.github.io>
- **入库日期：** 2026-10-31
- **线索来源：** [一张照片变成仿真场景，机器人真能用吗？｜附代码与项目入口](../blogs/wechat_embodied_station_50_papers_scenerig_photo_to_sim_2026-10-31.md)（具身智能小站，2026-10-31）
- **一句话说明：** 将场景与扰动表征分离，以潜空间干预估计移除扰动的收益；仿真和Franka实验支持风险归因，当前仍依赖训练时已知扰动及其标签。

## 开源状态

- **项目页未列 GitHub**（步骤 2.5 核查，2026-10-31）：项目页 HTTP 200，未见 GitHub 链接或 coming soon 字样。

## 核心摘录（公众号转述，未核验原文表格）

- 出现视觉扰动，先判断该修哪一种。
- 将场景与扰动表征分离，以潜空间干预估计移除扰动的收益；仿真和Franka实验支持风险归因，当前仍依赖训练时已知扰动及其标签。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-vla-corruption-failure-attribution](../../wiki/entities/paper-vla-corruption-failure-attribution.md)
- [单图重建仿真、VLA 适配评测与跨形态世界模型：具身智能小站 10-31 期 50 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-31-50-papers-technology-map.md)

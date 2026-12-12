# LAYS: Cross-View Yaw Estimation in Location Uncertainty with Line-Aligning Yaw Scoring

> 来源归档（ingest）

- **标题：** Cross-View Yaw Estimation in Location Uncertainty with Line-Aligning Yaw Scoring
- **类型：** paper
- **arXiv：** 2606.22094
- **出处：** ECCV 2026 Oral
- **项目页：** <https://tho-kn.github.io/projects/LAYS/>
- **论文：** <https://arxiv.org/abs/2606.22094>
- **代码：** 未开源（项目页无 GitHub）
- **入库日期：** 2026-09-12
- **最后更新：** 2026-09-12
- **一句话说明：** 在约 20 m 位置不确定下，用地面列与卫星径向线对齐的 3D 投票实现亚度级跨视角航向估计。

## 核心论文摘录

### 1) 问题与动机

- **核心贡献：** 在约 20 m 位置不确定下，用地面列与卫星径向线对齐的 3D 投票实现亚度级跨视角航向估计。
- **机构：** 首尔大学（Seoul National University）等

### 2) 方法要点

- 详见项目页与 arXiv PDF；本 source 为导航归档，不复述全文。

### 3) 开源与复现

- **开放程度：** 未开源


## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2606-22094-lays.md`](../../wiki/entities/paper-sa-2606-22094-lays.md)
- 项目页：[`sources/sites/lays-project.md`](../sites/lays-project.md)

## 本轮一手核对

- **通读：** 已完成
- [arXiv 2606.22094v2](https://arxiv.org/html/2606.22094v2)：§1–5、正文表格与附录 A–K，区分候选位置/航向的证据聚合和作者另做的下游 FG2 定位。核对官方项目页见论文、演讲/海报和 MGL Dataset，未见模型实现入口。
- 表 1 的 MGL ±20 m 位置扰动条件下，分别有 ±45°、±180° 两个航向范围；34.81% 是后者的“小于 1°”阈值比例，不是整体平均误差。附录 H 的 VIGOR 计算时间测于 RTX A6000，不等于传感器到输出时延。

# DGSfM: Depth-Guided Scale-Aware Global Structure-from-Motion

- **类型：** paper
- **作者：** Sithu Aung、Viktor Kocur、Yaqing Ding、Torsten Sattler、Zuzana Kukelova
- **机构：** Czech Technical University in Prague（VRG/FEE 与 CIIRC）、Comenius University in Bratislava（FMPH）、Southeast University
- **日期：** 2026-07-10 v1；2026-11-27 v3
- **发表：** ACCV 2026 Oral；[会议官方获奖名单](https://accv2026.org/awards/) Best Paper Award，[官方日程](https://accv2026.org/conference-program/) O1-4。
- **原文：** [arXiv:2607.09507v3](https://arxiv.org/abs/2607.09507v3) · [PDF](https://arxiv.org/pdf/2607.09507v3)
- **项目页：** [DGSfM](https://dgsfm.github.io/) · [站点归档](../sites/dgsfm.md)
- **代码：** [sithu31296/DGSfM](https://github.com/sithu31296/DGSfM) · [源码归档](../repos/dgsfm.md)
- **核对范围：** 最新 v3 PDF 28 页，正文 §1–6、公式 1–17、图 1–3、表 1–4、附录 A1 实验设置、A2 附加评测（表 A1–A7，LaMAR、GT 内参、点云、263 个失败场景、边筛选与时间拆分）、A3 图 A1–A3 及参考文献；2026-12-28 对照项目页、官方会议奖项与固定源码。
- **通读：** 已完成

## 摘录与核对

- §3：RePoseD、Doppelgangers++、三元组支持边剪枝、双向重投影及相对深度误差、log 尺度平均（固定规范）、最大生成树相机与深度点初始化，最后 GLOMAP 式定位和 BA。共同重建尺度不是绝对度量真值。
- §4：ETH3D LoMa-B AUC@5° 85.43 vs GLOMAP 64.84；无 Doppelgangers++ 为 78.78。RoMa v1 88.33；IMC2021 76.30@10°，Pi3+BA 78.67。Runtimes 单列深度推理 3.35s；附录完整时间 61.67s vs GLOMAP 58.90s，不是所有条件下更快。
- A1：Xeon Gold 6150 + V100 32GB。22 个 ETH3D 场景；9 个 IMC2021 场景中分别 5/10/25 图片 bag 100/50/25 个变化，每场景 exhaustive matching。RANSAC 1000 次、Sampson 1.0、重投影 16.0、Doppelgangers++ 0.8、triplet 0.6、深度过滤重投影 12.0 和相对深度 0.3，于每边至少15 内点且内点率≥0.25；稀疏轨迹≥3 视图，稠密≥2。
- A2：LaMAR NavVis LIN 993、HGE 1,072 图，LoMa 前端 MegaLoc top50 检索。GT 内参与未知内参结果分开，稠密点云完整度和精度分别报告。IMC2021 263/1559 个明显退化场景多远景深度错误；当前无自动回退机制。作者报告指标，不是独立复现或机器人部署验证。

- **对 wiki 的映射：** [DGSfM](../../wiki/entities/paper-dgsfm.md)

# Entity3R: An End-to-End Entity-Aware Geometric Foundation Model

> 来源归档（paper）

- **原文：** [arXiv:2611.35909v1](https://arxiv.org/abs/2611.35909v1) · [PDF](https://arxiv.org/pdf/2611.35909v1) · [HTML](https://arxiv.org/html/2611.35909v1)
- **作者：** Jinfeng Liu、Runsong Zhu、Wei Yin、Xiaoyang Guo、Yanqi Bao、Weiqiang Ren、Qian Zhang、Zhengqing Chen、Dan Xu。
- **机构：** 香港科技大学（HKUST）、香港中文大学（CUHK）、地平线机器人（Horizon Robotics）。
- **版本：** 2026-11-26 提交的 arXiv v1。
- **核查日期：** 2026-12-15。
- **通读：** 已完成
- **核对范围：** 22 页 PDF，正文 §1–6、表 1–3、附录 A.1–A.5 的训练、数据、几何对照、耗时和局限。
- **对应节点：** [Entity3R](../../wiki/entities/paper-entity3r.md)

## 核对要点

- §3：高分辨率逐帧编码与低分辨率全局几何融合；全局对象查询用掩码监督，不依赖类别词表。余弦匹配只用于可选的跨块关联。
- §4、表 8：EntityWorld 约 8,480 万帧 / 36 万条序列；其中 EntityWorld-Game 为 1,430 万帧 / 14.3 万条序列，语料不等同于数据发布。
- 表 3、11、13：分块扩大可处理帧数，并改善部分场景中实例关联；显存及耗时需注明设备、输入宽度、帧数。附录还报告全局骨干内存和背景区域欠分割的问题。

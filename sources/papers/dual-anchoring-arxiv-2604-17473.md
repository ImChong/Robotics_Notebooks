# Dual-Anchoring: Addressing State Drift in Vision-Language Navigation

- **作者：** Kangyi Wu、Pengna Li、Kailin Lyu、Xi Lin、Lin Zhao、Qingrong He、Jinjun Wang、Jianyi Liu。
- **机构：** 西安交通大学、中国科学院自动化研究所、中国科学院大学、约翰霍普金斯大学、京东探索研究院（Joy Future Academy, JD）、小鹏汽车。按 arXiv v4 首页列全。
- **版本：** [arXiv:2604.17473v4](https://arxiv.org/abs/2604.17473v4)（2026-04-19 首投，2026-06-23 修订）与 [ECCV 2026，DOI 10.1007/978-3-032-36984-0_24](https://doi.org/10.1007/978-3-032-36984-0_24)（2026-09-25 在线出版）为同一论文。
- **原文：** [v4 全文](https://arxiv.org/pdf/2604.17473v4) · [Springer 补充材料](https://media.springernature.com/original/springer-static/esm/chp%3A10.1007%2F978-3-032-36984-0_24/MediaObjects/691072_1_En_24_MOESM1_ESM.pdf)
- **开放状态：** 论文承诺发布代码、数据生成流程与所采数据，入库日未在[团队与作者入口](../sites/dual-anchoring.md)核实官方仓库、权重或数据下载。
- **入库日期：** 2026-12-21
- **核对范围：** 通读 arXiv v4 全部 19 页（§1–5、图 1–6、表 1–4、参考文献）和 Springer 补充材料全部 13 页（附录 A–B、表 S1–S2、图 S1–S4）。会议版书目信息据出版页，正文以 v4 为准。
- **通读：** 已完成

## 核心摘录与 wiki 映射

1. **两种监督（§3.1–3.3、图 2–3）**。进度标注仅看当前及之前的帧，按原指令措辞提取已完成的前缀。地标标注可离线看完整视频，过滤首次出现顺序不符的地标。训练时以最近经过的地标帧为目标，让模型从视觉历史中恢复该帧的 SAM 特征。见[双锚定原理](../../wiki/entities/paper-dual-anchoring.md#核心原理)。
2. **训练与部署（§3.4、附录 A）**。360 万条进度标注和 93.7 万条地标标注辅助导航预训练，随后混入约 24 万条 DAgger 样本及通用图文、视频问答数据。表 S1 给出 32 个输入帧、8 个历史帧及 0.1 的地标损失权重。真机上将远端预测的离散动作换成机载速度指令。见[工程实践](../../wiki/entities/paper-dual-anchoring.md#工程实践)。
3. **评测（§4、附录 B）**。表 2 的 R2R-CE / RxR-CE 未见验证集成功率分别为 65.6% 和 61.7%。表 3 正文区分了控制训练样本总数的标准混合与直接增添标注的全量设置。图 5 报告的是按路径长度分组的相对提升。Go2 部署展示轨迹，未列多次真机任务的总体成功率。见[评测与消融](../../wiki/entities/paper-dual-anchoring.md#与-streamvln-的对比评测与消融)。

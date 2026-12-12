# UpMimic：异构人—物交互的统一物理落地

- **类型：** arXiv 预印本
- **作者：** Junyu Zhang、Sirui Xu、Margaret Kostyrko、Xiaohan Zhang、Shichen Liu、Kai Xu、Yu-Xiong Wang、Liangyan Gui、Gerard Pons-Moll、Yuxuan Xue
- **机构：** Impossible Inc.、University of Tübingen / Tübingen AI Center、Max Planck Institute for Informatics、University of Illinois Urbana-Champaign
- **固定原文：** [arXiv:2612.17239v1](https://arxiv.org/pdf/2612.17239v1)，2026-12-10
- **官方项目页：** [UpMimic](https://yuxuan-xue.com/upmimic/)
- **通读：** 已完成
- **核对范围：** 核对正文 §3–5、图 2–6、表 1–4，以及补充材料中的训练、评测筛选、长序列止点和 G1 协议（表 S3–S9）。未运行仿真或验证真机。

## 关键事实

- 人体主实验使用 7 套捕捉数据、13,549 条训练动作、157 个训练物体和 504 个成人体型。身体参考经目标体型正运动学重放，不使用参考手指轨迹；控制器通过对象坐标中的抓取种子、接触区域和独立手部输出补全手指动作。
- 表 1 的新体型捕捉留出、文本生成与视频重建分别是 90.1%、89.7% 和 70.0% Succ@8。该指标不是一次尝试成功率。文本和视频只是参考轨迹的来源，执行还需几何、参考手腕和抓取引导；补充表 S6 含被筛除片段的结果。
- G1 在仿真中使用单独训练的策略、运动学重定向参考和较宽松的接触条件。§4.2 的捕捉留出结果为 91.2%，补充表 S9 对应至多 10 秒；补充材料给出的完整序列是 79.2%。官方项目页说明画廊的所有片段都来自仿真且仅显示成功尝试。
- 项目页标注 Code soon；暂无可核实的官方可运行源码发布。

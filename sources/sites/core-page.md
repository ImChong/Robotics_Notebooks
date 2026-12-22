# CoRe-page（Humanoids 2025 项目页）

> 来源归档（ingest）

- **标题：** CoRe: A Hybrid Approach of Contact-aware Optimization and Learning for Humanoid Robot Motions
- **类型：** site / project-page
- **URL：** <https://tmjeong1103.github.io/CoRe/>（[站点版本 f63df72](https://github.com/tmjeong1103/CoRe/tree/f63df72670fb569afbd6a4139705dcf3d1f05599)）。原 `/CoRe-page/` 路径 2026-12-22 返回 404。
- **核对范围：** 2026-12-22 通读作者项目页的正文、系统概览、方法四步、实验设置与结果表、BibTeX，核对 Code 按钮与对应仓库标签。未通读 IEEE 付费论文，未据视频估计成绩。
- **通读：** 已完成

- **入库日期：** 2026-08-15
- **配套论文：** Humanoids 2025，pp. 293–300，DOI [10.1109/Humanoids65713.2025.11203055](https://doi.org/10.1109/Humanoids65713.2025.11203055)
- **配套代码：** [RIMKit](https://github.com/tmjeong1103/RIMKit)，见[固定版本记录](../repos/rimkit-core-2026-12.md)。`tmjeong1103/CoRe` 承载项目网页，软件的 [v0.1.0 标签](https://github.com/tmjeong1103/RIMKit/tree/v0.1.0) 在 RIMKit 仓库（`8a917482`）。

## 一句话摘要

高丽大学 / KIST / UIUC 的 **Contact-aware motion Refinement（CoRe）** 官方站点：展示「文本生成人体运动 → 机型重定向 → 接触约束优化精炼 → 接触感知奖励 RL」管线，以及全身 / 轮式 / 上身三类人形上的仿真与真机视频。

## 公开信息要点

- **录用：** 2025 IEEE-RAS 24th International Conference on Humanoid Robots（Humanoids），Seoul
- **作者：** Taemoon Jeong†、Yoonbyung Chai†、Sol Choi、Jaewan Bak、Chanwoo Kim、Jihwan Yoon、Yisoo Lee、Jongwon Lee、Kyungjae Lee、Joohyung Kim、Sungjoon Choi\*（†共同一作）
- **开放范围：** RIMKit 发布了重定向与接触精炼实现，不能据此推断文章的强化学习训练流程也完整公开。
- **实验：** 成功要求不跌倒并完成至少 90% 的动作时长。简单静态、行走、复杂自碰动作三组分别为 100%、73.3%、66.7%。项目页未逐项列出样本量。

- **无 arXiv：** 截至 2026-08-15 未检索到公开预印本；可读入口为项目页摘要 + IEEE Xplore

## 方法四步（项目页 Proposed Method）

1. **Contact Segment Detection** — 由趾轨迹识别可靠足–地接触 \(\mathcal{C}_f\)
2. **Contact-Constrained Trajectory Optimization** — 消脚滑与浮空，平滑基座
3. **Feet Orientation Adjustment** — 优化支撑相足偏航
4. **Collision-handling and Smoothing** — 自碰位置修正 + 轨迹平滑

## 为何值得保留

- **非 PDF 证据：** 三类具身迁移视频与 (A) 精炼 / (B) RL 两段系统图，补 IEEE 付费墙。
- **三角溯源：** 项目页 ↔ Humanoids 论文 ↔ CoRe 软件仓。

## 对 wiki 的映射

- [CoRe](../../wiki/entities/paper-core.md)
- [16 个重定向与跟踪方法](../../wiki/overview/retargeting-vs-general-tracking-speedup-2026-11.md)

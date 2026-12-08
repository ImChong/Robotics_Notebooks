# PAT: A Local Physical Agent That Teaches Its Own VLA｜原文归档

- **作者与机构：** Juyi Lin、Siyuan Ma、Yu Qi、Jingwu Luo、Xiaomeng Yang、Chence Yang、Sen Fang、Geng Yuan、Yanzhi Wang；Northeastern University、香港中文大学、University of Georgia、Rutgers University。
- **版本：** arXiv:2612.04896v1，2026-12-03 提交。
- **链接：** <https://arxiv.org/abs/2612.04896v1> · [PDF](https://arxiv.org/pdf/2612.04896v1) · [作者项目页](https://lukelin-web.github.io/pat-website/)。
- **核对范围：** 作者 PDF 正文第 1–5 节、算法 1、表 1、3、4、附录中的任务生成、数据筛选、编排蒸馏、统计分析与 §K 真机实验；另核对项目页的作者、仿真对照、真机演示及代码入口状态。
- **通读：** 已完成
- **开放状态：** 截至 2026-12-08，项目页可公开读取，含视频、结果与排行榜；未见官方 PAT 训练/部署仓库、专用权重或轨迹集。上游开源模型不等于 PAT 产物已发布。
- **Wiki：** [PAT](../../wiki/entities/paper-pat-local-physical-agent.md)。

在同协议 RoboVoLo，π₀.₅ 单独运行 12.4%，冻结执行器的 PAT 31.0%，完整 PAT 33.9%。因此 21.5 个百分点是整体组合相对单独策略，不是执行器自举单项收益。附录 K 的 UR3 对照以人工成功标注筛选真机收集数据，保留仿真蒸馏的编排器。部署不调用云 API，不代表蒸馏阶段未用云端教师。

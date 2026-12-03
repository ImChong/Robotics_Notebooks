# Real2SimHub：Awesome-Real2Sim 官方研究地图

- **维护方：** Real2SimHub / PKU-VaLuE-Lab。
- **原文：** [Awesome-Real2Sim 固定提交 f0dbc9a](https://github.com/Real2SimHub/Awesome-Real2Sim/tree/f0dbc9ad79b4fe4c88d37dadb4dd355ed0c81d27) · [贡献说明](https://github.com/Real2SimHub/Awesome-Real2Sim/blob/f0dbc9ad79b4fe4c88d37dadb4dd355ed0c81d27/CONTRIBUTING.md) · [社区首页](https://real2simhub.github.io/)。
- **核对范围：** 2026-12-03 读官方地图 README 的路线、分类、交付与评测说明，核对 `data/works.json`、`data/taxonomy.json`、贡献说明和生成入口；不将清单编译视为逐篇论文通读。
- **通读：** 已完成

固定提交的 JSON 有 290 条记录：核心方法 163、相邻方向 23、基准 54、数据集 25、综述 25。相邻方向也使用 JSON 的 `kind=method`，不能把 186 条都计算为核心方法。方法按可执行交付物区分物性孪生、单资产、场景、程序和学习式模拟器；评测按被评系统交付什么来分。根目录未见独立 LICENSE；不把 Real2SimLab 的 Apache-2.0 自动套给研究地图、Logo 或条目指向的论文和数据。

`scripts/build.py --check` 已从数据和分类重算 README、图册与站点结果，通过生成一致性校验；未逐一访问全部外链或重跑论文。

**对 Wiki 的映射：** [Awesome-Real2Sim](../../wiki/entities/real2simhub-awesome-real2sim.md)。

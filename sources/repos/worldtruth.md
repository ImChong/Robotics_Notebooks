# worldtruth 官方仓

- **代码：** https://github.com/worldtruth-benchmark/WorldTruth
- **论文：** [归档](../papers/worldtruth.md)

- **补核日期：** 2026-12-15。此前只见许可；README 的发布记录注明 12 月 11 日已发布 A、T 两轨评估代码。
- **固定提交：** [a0c7f16](https://github.com/worldtruth-benchmark/WorldTruth/tree/a0c7f16dbc5ade1bf20912d8b1d258e82b4c124c)。
- **核对范围：** `pyproject.toml` 注册 CLI；`worldtruth/evaluation/demo.py` 合成样例及固定响应；`worldtruth/evaluation/cli.py` 读取视频对清单、选择指标、可选离线 ReplayJudge 并写报告。未执行生成模型、裁判或线上提交。
- **尚未发布：** README 仍把构建 harness 和审阅 UI 标为待发布。

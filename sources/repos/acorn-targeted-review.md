# ACORN 官方实现归档

- **仓库与固定版本：** [timmh/acorn @ 7e7902a](https://github.com/timmh/acorn/tree/7e7902acca2886803b5202696e089e8e25522e17)，MIT 许可。Git HEAD 与下载归档的 PAX commit 注释一致。
- **论文：** [ACORN 一手归档](../papers/acorn-arxiv-2609-25657.md)
- **依赖边界：** 仓库提供 CameraTrapExample.ipynb、预处理、拟合、复核、导出与分析脚本。论文完整数据流程需要外部数据、缓存和环境协变量（README 提到 Google Earth Engine），不将公共代码等同于完整离线研究包。
- **核对范围：** 通读官方 README；核查 `pyproject.toml`、`scripts/03_run_reviews.py`、`src/occubed/run_reviews.py`、`score_calibration.py`、`review_policies.py`、`cs_calibrated.py` 的主路径，及官方 notebook 与单测目录。
- **通读：** 已完成

## 运行证据

`03_run_reviews.py` 经 Python Fire 调用 `occubed.run_reviews.main`；单数据集/物种设置选择 `run_real_data_experiment`，创建用于比对的全标注 Bernoulli oracle，调用 `run_cs_experiment` 进行分数校准和占域拟合。在既有有标注数据上回放复核时，仅将当轮选中的标签加入复核 mask；不进行实际派单，也不重新训练 Perch/SpeciesNet。持久化模式保存每轮诊断及累计复核轨迹。未运行依赖许可、外部数据及网络环境的生态建模任务。

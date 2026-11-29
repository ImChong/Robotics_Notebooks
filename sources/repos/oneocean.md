# OneOcean 官方实现 / OneOcean Official Implementation

- **仓库：** https://github.com/NEBULIS-Lab/OneOcean
- **固定版本：** [c20c3c44a4a9bbf4b84eb17a82a9a74376566414](https://github.com/NEBULIS-Lab/OneOcean/tree/c20c3c44a4a9bbf4b84eb17a82a9a74376566414)，MIT。
- **作者入口：** [项目](https://nebulis-lab.com/OneOcean/) · [在线演示](https://nebulis-lab.github.io/OneOcean/demo/) · [论文归档](../papers/oneocean_arxiv_2611_34925.md)
- **环境数据：** [Zenodo 10.5281/zenodo.18837700](https://doi.org/10.5281/zenodo.18837700)（存档标示 CC BY 4.0）及[作者项目链接的 Hugging Face](https://huggingface.co/datasets/anonymous321123/OneOcean_Environment_Dataset)。原始数据使用条款单独核对。
- **核对范围：** 官方 README、核心数据契约、固定版本的切片导出、单回合入口、环境步进与记录器、HoloOcean 入口及 ROS 2 接口文档；未验证全部场景或大规模评测。
- **通读：** 已完成

## 运行入口与边界

- `benchmark_core.cli.export_drift_cache` 从 NetCDF 导出指定时间、深度的 `utotal` / `vtotal` 及可用地形和掩码，生成 NPZ 和索引 JSON。
- `benchmark_core.cli.run` 构造 `EnvConfig`、任务与控制器预设，按种子初始化 `HeadlessOceanEnv`，反复调用 `step`；输出逐步记录、指标 JSON、验证结果与根目录 manifest。`run_matrix` 批量执行配置。
- 本地在固定版本复验 `test_benchmark_determinism.py`、`test_benchmark_6dof_stability.py` 和 `test_benchmark_recorder_integrity.py`，合计 3 项通过；使用测试夹具而非重跑论文海况。
- `tracks/oceangym_benchmark/export_current_series_npz.py` 生成时间序列，`run_task_suite.py` 使用另装的 HoloOcean/Ocean 场景实现；ROS 2 Jazzy 桥接是可选适配。重建 COPERNICUS 数据需账号，不应在普通配置里提交凭据。

- **Wiki：** [OneOcean](../../wiki/entities/paper-oneocean-marine-robotics-benchmark.md)

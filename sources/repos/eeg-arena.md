# EEG-Arena 公开框架与数据入口

- **项目：** https://eeg.fm/benchmarks/ · https://eeg.fm/leaderboards/
- **代码：** [OrangeP0P/eeg-arena@b2ea1f64](https://github.com/OrangeP0P/eeg-arena/tree/b2ea1f641b8cafacd5a777be16cb2877615f8254)
- **数据：** https://www.modelscope.cn/datasets/orangeeg/eeg-arena
- **许可：** 主项目 MIT；第三方模型、数据、权重受各自条款，不由 MIT 覆盖。
- **核对范围：** 官网介绍、固定 602 项文件树、README（数据准备、模型下载、注册、任务、评测与结果）、LICENSE、run_single_experiment.py、run_batch_experiments.py、models/registry.py、trainer/finetune_trainer.py、evaluator/evaluate.py、MIND tiny 配置。AST 静态解析。
- **通读：** 已完成
- **核验日期：** 2026-12-29

单实验入口 run_single_experiment.py → get_model_config/resolve_weight_path/resolve_split_args → get_finetune_adapter(params.model).get_data_loader（HDF5 缓存或原始数据转换）→ get_model → Trainer.train（最佳验证状态恢复，final test）→ ExperimentTracker 实验日志。批实验 JSON + 多 GPU 调度；官方 README 提醒全缓存至少3TB，不是仓库即包含所有底层数据。ModelScope 对可再分发的部分数据提供缓存下载入口，未枚举验证全量可用文件；也可从原始数据构建。当前 README 已添加 MIND-EEG/UBM 等，动态 leaderboard 并非2026-09 v1 固定的30模型+25基线。未下载全体数据或权重、未执行评测。

- [论文通读](../papers/eeg-arena-arxiv-2609-32743.md)

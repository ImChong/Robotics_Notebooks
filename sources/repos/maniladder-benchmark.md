# ManiLadder Benchmark 官方实现

- **仓库：** https://github.com/HeegerGao/ManiLadder-Benchmark
- **核对版本：** `936c50effd7ab2e312bcb8cf98d142f6d9a20ef4`（2026-11-19），仓库 MIT。
- **环境：** CUDA；作者指定 [genesis-maniladder v0.3.6-maniladder.1](https://github.com/HeegerGao/genesis-maniladder/tree/v0.3.6-maniladder.1)，不是 PyPI 的普通 Genesis 包。π₀.₅ 需独立 OpenPI 环境。
- **数据：** [原始轨迹和视频](https://huggingface.co/datasets/Linslab/ManiLadder_Dataset)、[预处理数据](https://huggingface.co/datasets/ChongkaiGao/ManiLadder_preprocessed_dataset)。原始目录内容因任务而异，不能把 HF 视频行数当示教轨迹数。
- **模型：** [合并发布](https://huggingface.co/Linslab/ManiLadder_Models)，含小型流匹配、π₀.₅ LoRA 和 Astra 冻结控制器。模型卡列出流匹配缺 `PressFitSoftPeg-v1`（111 项）；π₀.₅ 单任务和 Astra 各 112 项。
- **核对范围：** README、任务目录与注册表、流匹配主流水线及评测器、示范例外测试、Hugging Face 数据卡/模型卡；静态比对目录与注册表 112 个唯一 ID，每级 28；三份 shell 入口通过 `bash -n`。没有 CUDA 实机运行或下载全部权重。
- **通读：** 已完成

## 入口与复现边界

1. `scripts/run_pipeline.sh` 依次调 `generate_demos.py`、`maniladder.data.preprocess_for_il`、`extract_radio_features`、`flow_matching.train`、`flow_matching.evaluate`。流水线结束评估的是最终检查点，论文校准用训练期间的峰值。
2. `scripts/eval_flow_matching.sh` 读取检查点、归一化统计，调用评测模块；模块按任务 ID 建环境，按显式指定的种子重置，执行 RADIO 特征与动作块，读取环境的 success 条件并生成逐回合及均值统计。
3. 仓库 shell 便捷入口默认 20 评测回合。要对比论文 50 回合的结果，须显式设置流水线 `EVAL_EPISODES=50`（独立评估脚本为 `EPISODES=50`），并固定检查点、归一化统计及评测种子。
4. 并非每项都能用专家脚本重采。官方测试将 `ReorientPen-v1` 列为遥操作例外。

## 关联

- [论文归档](../papers/maniladder-arxiv-2611-16374.md)
- [规范知识节点](../../wiki/entities/paper-maniladder-manipulation-benchmark.md)

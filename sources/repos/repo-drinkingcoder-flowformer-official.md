# drinkingcoder/FlowFormer-Official：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/drinkingcoder/FlowFormer-Official
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `6ba7ea82b45394d3a7a25808399695427c9febd8` 提交下的 `README.md`、`run_train.sh`、`train_FlowFormer.py`、`evaluate_FlowFormer.py`、`evaluate_FlowFormer_tile.py`、`alt_cuda_corr/setup.py`、`alt_cuda_corr/correlation.cpp`、`configs/`（`default.py` / `sintel.py` / `kitti.py` / `small_things_eval.py`）、`core/FlowFormer/__init__.py` 与 `core/FlowFormer/LatentCostFormer/transformer.py`。
- **通读：** 已完成
- **核对的提交：** `6ba7ea82b45394d3a7a25808399695427c9febd8`
- **README：** https://github.com/drinkingcoder/FlowFormer-Official/blob/6ba7ea82b45394d3a7a25808399695427c9febd8/README.md
- **文档段落：** News、Data Preparation、Requirements、Training、Models、Evaluation
- **核对结论：** 该仓库为 ECCV 2022 论文 FlowFormer 的官方 PyTorch 实现（Apache-2.0 许可），以 Transformer 架构在潜空间代价体上迭代估计稠密光流。模型由 `build_flowformer(cfg)` 构建 `LatentCostFormer` 家族中的 `FlowFormer`（包含 `context_encoder`、`MemoryEncoder` 与 `MemoryDecoder`），支持四阶段训练脚本 `run_train.sh`（FlyingChairs -> FlyingThings3D -> Sintel -> KITTI）与 `evaluate_FlowFormer.py` / 分块滑窗高斯加权推理脚本 `evaluate_FlowFormer_tile.py`，并包含可选 CUDA 相关性扩展 `alt_cuda_corr`。预训练模型权重与标准光流数据集需按 README 外链自行准备。
- [README.md](https://github.com/drinkingcoder/FlowFormer-Official/blob/6ba7ea82b45394d3a7a25808399695427c9febd8/README.md)
- [train_FlowFormer.py](https://github.com/drinkingcoder/FlowFormer-Official/blob/6ba7ea82b45394d3a7a25808399695427c9febd8/train_FlowFormer.py)
- [evaluate_FlowFormer_tile.py](https://github.com/drinkingcoder/FlowFormer-Official/blob/6ba7ea82b45394d3a7a25808399695427c9febd8/evaluate_FlowFormer_tile.py)
- [core/FlowFormer/LatentCostFormer/transformer.py](https://github.com/drinkingcoder/FlowFormer-Official/blob/6ba7ea82b45394d3a7a25808399695427c9febd8/core/FlowFormer/LatentCostFormer/transformer.py)

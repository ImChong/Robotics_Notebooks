# XiaoyuShi97/FlowFormerPlusPlus：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/XiaoyuShi97/FlowFormerPlusPlus
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `c33de90f35af3fac1a55de6eac58036dd8ffb3b3` 下的 `README.md`、`run_train.sh`、`pretrain_FlowFormer_maemask.py`、`train_FlowFormer.py`、`evaluate_FlowFormer_tile.py`、`alt_cuda_corr/setup.py`、`alt_cuda_corr/correlation.cpp` 与 `configs/`（`default.py`、`pretrain_config.py`、`things.py`、`sintel.py`、`kitti.py`、`submissions.py`）。
- **通读：** 已完成
- **核对的提交：** `c33de90f35af3fac1a55de6eac58036dd8ffb3b3`
- **README：** https://github.com/XiaoyuShi97/FlowFormerPlusPlus/blob/c33de90f35af3fac1a55de6eac58036dd8ffb3b3/README.md
- **维护方短描述：** FlowFormer++: Masked Cost Volume Autoencoding for Pretraining Optical Flow Estimation
- **核对结论：** 该仓库为 CVPR 2023 论文《FlowFormer++: Masked Cost Volume Autoencoding for Pretraining Optical Flow Estimation》的官方代码实现（README 声明采用 Apache 许可，GitHub API 未识别出独立 `LICENSE` 文件）。项目基于 `PerCostFormer3` 架构（以 `twins` 作为特征/上下文编码骨干，配合交替注意力成本体编码器与 GMA 门控解码器）开展两阶段训练：首先运行 `pretrain_FlowFormer_maemask.py --stage youtube` 在 YouTubeVOS 上进行掩码成本体自编码预训练，随后通过 `run_train.sh` 依次调用 `train_FlowFormer.py` 在 FlyingChairs、FlyingThings3D、Sintel 与 KITTI 上微调，并使用 `evaluate_FlowFormer_tile.py` 执行分块滑窗推理与基准提交生成；仓内另附可选 CUDA 相关性扩展 `alt_cuda_corr`。本次核对仅基于静态源码与配置检查，未编译 CUDA 扩展或运行光流训练与评测。
- [README.md](https://github.com/XiaoyuShi97/FlowFormerPlusPlus/blob/c33de90f35af3fac1a55de6eac58036dd8ffb3b3/README.md)
- [pretrain_FlowFormer_maemask.py](https://github.com/XiaoyuShi97/FlowFormerPlusPlus/blob/c33de90f35af3fac1a55de6eac58036dd8ffb3b3/pretrain_FlowFormer_maemask.py)
- [train_FlowFormer.py](https://github.com/XiaoyuShi97/FlowFormerPlusPlus/blob/c33de90f35af3fac1a55de6eac58036dd8ffb3b3/train_FlowFormer.py)
- [evaluate_FlowFormer_tile.py](https://github.com/XiaoyuShi97/FlowFormerPlusPlus/blob/c33de90f35af3fac1a55de6eac58036dd8ffb3b3/evaluate_FlowFormer_tile.py)

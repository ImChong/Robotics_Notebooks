# princeton-vl/RAFT-Stereo：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/princeton-vl/RAFT-Stereo
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`demo.py`、`evaluate_stereo.py`、`train_stereo.py`、`core/raft_stereo.py`、`core/corr.py`、`core/extractor.py`、`core/update.py`、`core/stereo_datasets.py`、`sampler/setup.py`（提交 `6e93ed2169bd858dbb43033988563f3b0bb49506`）。
- **通读：** 已完成
- **核对的提交：** `6e93ed2169bd858dbb43033988563f3b0bb49506`
- **README：** https://github.com/princeton-vl/RAFT-Stereo/blob/6e93ed2169bd858dbb43033988563f3b0bb49506/README.md
- **文档段落：** 环境配置、数据集目录约定、RVC 2022 模型、Demo 推理、视差转深度公式、评测与训练、可选 CUDA 采样器
- **核对结论：** 该仓库为 3DV 2021 最佳学生论文《RAFT-Stereo: Multilevel Recurrent Field Transforms for Stereo Matching》的官方 MIT 协议 PyTorch 实现，专注于由校正双目图像对直接迭代估计水平视差场（`RAFTStereo` 在迭代更新中强制 `delta_flow[:, 1] = 0.0` 将光流投影到极线上）。模型由 `BasicEncoder` / `MultiBasicEncoder`、一维相关体金字塔（`CorrBlock1D`、`PytorchAlternateCorrBlock1D`、`CorrBlockFast1D`、`AlternateCorrBlock`）、多尺度循环更新块 `BasicMultiUpdateBlock`（三层 `ConvGRU` 支持 `--slow_fast_gru`）以及凸组合上采样模块组成。仓库提供 `demo.py`（图像对推理与 `.npy` 视差导出）、`evaluate_stereo.py`（ETH3D/KITTI/FlyingThings3D/Middlebury 评测）与 `train_stereo.py`（序列 L1 损失训练），并可选在 `sampler/` 编译 `corr_sampler` CUDA 扩展加速相关查找。
- [README.md](https://github.com/princeton-vl/RAFT-Stereo/blob/6e93ed2169bd858dbb43033988563f3b0bb49506/README.md)
- [core/raft_stereo.py](https://github.com/princeton-vl/RAFT-Stereo/blob/6e93ed2169bd858dbb43033988563f3b0bb49506/core/raft_stereo.py)
- [demo.py](https://github.com/princeton-vl/RAFT-Stereo/blob/6e93ed2169bd858dbb43033988563f3b0bb49506/demo.py)
- [train_stereo.py](https://github.com/princeton-vl/RAFT-Stereo/blob/6e93ed2169bd858dbb49506/train_stereo.py)

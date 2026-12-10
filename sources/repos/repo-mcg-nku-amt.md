# MCG-NKU/AMT：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/MCG-NKU/AMT
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `70f988fbfc0d3d458beba1ee49caf876e57968fe` 提交下的 `README.md`、`LICENSE`、`cfgs/AMT-S.yaml`、`networks/AMT-S.py`、`demos/demo_2x.py`、`demos/demo_8x.py`、`scripts/train.sh`、`train.py` 与 `benchmarks/`（`adobe240.py` / `gopro.py` / `snu_film.py` / `speed_parameters.py`）。
- **通读：** 已完成
- **核对的提交：** `70f988fbfc0d3d458beba1ee49caf876e57968fe`
- **README：** https://github.com/MCG-NKU/AMT/blob/70f988fbfc0d3d458beba1ee49caf876e57968fe/README.md
- **维护方短描述：** Official code for "AMT: All-Pairs Multi-Field Transforms for Efficient Frame Interpolation" (CVPR2023)
- **文档段落：** Web demos、Method Overview、Dependencies and Installation、Quick Demo、Benchmarks
- **核对结论：** 该仓库为 CVPR 2023 视频插帧论文 AMT（All-Pairs Multi-Field Transforms）的官方 PyTorch 实现，提供 `AMT-S`、`AMT-L`、`AMT-G` 等多档模型配置与网络定义。`networks/AMT-S.py` 通过 `SmallEncoder` 与 `BidirCorrBlock` 构造全对双向相关性体，结合 U-Net `Encoder` 与多级 `InitDecoder` / `IntermediateDecoder` / `MultiFlowDecoder` 和 `SmallUpdateBlock` 迭代精修多场光流并合成中间帧 `imgt_pred`。推理入口为 `demos/demo_2x.py` 与 `demos/demo_8x.py`，训练入口为 `scripts/train.sh` 调用 `train.py` 进行分布式训练；仓库根目录 `LICENSE` 为 `CC BY-NC 4.0` 非商业许可（GitHub 自动识别为 `NOASSERTION`）。
- [README.md](https://github.com/MCG-NKU/AMT/blob/70f988fbfc0d3d458beba1ee49caf876e57968fe/README.md)
- [networks/AMT-S.py](https://github.com/MCG-NKU/AMT/blob/70f988fbfc0d3d458beba1ee49caf876e57968fe/networks/AMT-S.py)
- [demos/demo_2x.py](https://github.com/MCG-NKU/AMT/blob/70f988fbfc0d3d458beba1ee49caf876e57968fe/demos/demo_2x.py)
- [train.py](https://github.com/MCG-NKU/AMT/blob/70f988fbfc0d3d458beba1ee49caf876e57968fe/train.py)

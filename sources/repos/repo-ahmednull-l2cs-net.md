# Ahmednull/L2CS-Net：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Ahmednull/L2CS-Net
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `a4d8f7fa5436a2b2b9f088471623b552a85811bd` 提交下的 `README.md`、`pyproject.toml`、`demo.py`、`train.py`、`l2cs/__init__.py`、`l2cs/model.py`、`l2cs/pipeline.py`、`l2cs/datasets.py`、`l2cs/results.py` 与 `l2cs/utils.py`。
- **通读：** 已完成
- **核对的提交：** `a4d8f7fa5436a2b2b9f088471623b552a85811bd`
- **README：** https://github.com/Ahmednull/L2CS-Net/blob/a4d8f7fa5436a2b2b9f088471623b552a85811bd/README.md
- **维护方短描述：** The official PyTorch implementation of L2CS-Net for gaze estimation and tracking
- **文档段落：** Installation、Usage、Demo、Community Contributions、MPIIGaze、Gaze360
- **核对结论：** 该仓库是视线估计与跟踪网络 `L2CS-Net` 的官方 PyTorch 实现（MIT 许可），通过 `pyproject.toml` 打包为 `l2cs` Python 包（依赖 PyTorch、OpenCV 与 `face_detection` 中的 `RetinaFace`）。模型主干 `L2CS` 输出 `fc_yaw_gaze` 与 `fc_pitch_gaze` 两个离散角度分类头（90 个 4° 区间），推理封装类 `Pipeline` 在 `step()` 中完成人脸检测、图像裁剪与缩放、离散分布 softmax 期望求连续角度（弧度）并返回 `GazeResultContainer`。训练脚本 `train.py` 与数据集类 `Gaze360`、`Mpiigaze` 支持分箱交叉熵与回归损失联合训练及留一受试者（leave-one-out）评测；预训练权重与数据集需按 README 外链单独下载。
- [README.md](https://github.com/Ahmednull/L2CS-Net/blob/a4d8f7fa5436a2b2b9f088471623b552a85811bd/README.md)
- [l2cs/pipeline.py](https://github.com/Ahmednull/L2CS-Net/blob/a4d8f7fa5436a2b2b9f088471623b552a85811bd/l2cs/pipeline.py)
- [l2cs/model.py](https://github.com/Ahmednull/L2CS-Net/blob/a4d8f7fa5436a2b2b9f088471623b552a85811bd/l2cs/model.py)
- [demo.py](https://github.com/Ahmednull/L2CS-Net/blob/a4d8f7fa5436a2b2b9f088471623b552a85811bd/demo.py)

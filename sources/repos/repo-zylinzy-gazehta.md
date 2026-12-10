# zylinzy/GazeHTA：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zylinzy/GazeHTA
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`run_train.py`、`src/args.py`、`src/train_gaze.py`、`src/model/GazeHTA.py`、`src/data/dataset.py`、`src/data/custom_dataset_data_loader.py`、`src/criteria/GOTDSetCriterion.py` 与 `src/criteria/GOTDEvaluation.py`。
- **通读：** 已完成
- **核对的提交：** `be9b4f82530e467525e6f2650d6b211b59a16bb9`
- **README：** https://github.com/zylinzy/GazeHTA/blob/be9b4f82530e467525e6f2650d6b211b59a16bb9/README.md
- **文档段落：** 入门指引、训练说明、评测说明、引用信息
- **核对结论：** 该仓库为 ICRA 2025 论文《GazeHTA: End-to-end Gaze Target Detection with Head-Target Association》的官方 PyTorch 实现，面向 GazeFollow 与 VideoAttentionTarget 数据集执行端到端多人视线目标检测与头部-目标关联。模型特征提取器（`GazeHTA.py`）基于 VPD / Stable Diffusion v1.5 冻结第一阶段 VQ 编码器与 UNet 多尺度特征（`UNetWrapper`），结合 `GazeInOutLight` 与查询解码输出头部热图、视线热图、视线内外判定及连接图，并通过匈牙利匹配损失 `GOTDSetCriterion`（源自 `object-aware-gaze-target-detection` 框架）训练及 `GOTDEvaluation` 评测 AUC、平均/最小距离与 HeadGazePairAP。仓库无顶层 `LICENSE` 文件，且依赖外部下载 Stable Diffusion v1.5 权重与原始数据集图像；本次仅做静态源码核对，未运行训练或评估验证。
- [run_train.py](https://github.com/zylinzy/GazeHTA/blob/be9b4f82530e467525e6f2650d6b211b59a16bb9/run_train.py)
- [src/train_gaze.py](https://github.com/zylinzy/GazeHTA/blob/be9b4f82530e467525e6f2650d6b211b59a16bb9/src/train_gaze.py)
- [src/model/GazeHTA.py](https://github.com/zylinzy/GazeHTA/blob/be9b4f82530e467525e6f2650d6b211b59a16bb9/src/model/GazeHTA.py)
- [src/criteria/GOTDEvaluation.py](https://github.com/zylinzy/GazeHTA/blob/be9b4f82530e467525e6f2650d6b211b59a16bb9/src/criteria/GOTDEvaluation.py)

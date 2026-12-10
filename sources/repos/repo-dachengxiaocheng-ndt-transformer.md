# dachengxiaocheng/NDT-Transformer：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/dachengxiaocheng/NDT-Transformer
- **入库日期：** 2026-12-10
- **核对范围：** 仓库全部 12 个文件（`README.md`、`LICENSE`、`config.py`、`train.py`、`evaluate.py`、`loading_pointclouds.py`、`loss/loss.py`、`models/NDTNetVlad.py`、`models/Transformer.py`、`models/NetVLAD.py`、`generating_queries/generate_training_tuples_baseline.py`、`generating_queries/generate_test_sets.py`）。
- **通读：** 已完成
- **核对的提交：** `51f90dfa4cffc207bdac23d9c669046d8deb7ea6`
- **README：** https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/README.md
- **维护方短描述：** This github is a supplementary material including data, code, trained model and demo for the paper "NDT-Transformer: Large-Scale 3D Point Cloud Localisation using the Normal Distribution Transform Representation"
- **核对结论：** 该仓库为 ICRA 2021 论文 NDT-Transformer 的 PyTorch 官方代码，面向大规模 3D 点云地点识别（基于 Oxford RobotCar 数据集的 NDT 单元网格表征）。网络主体 `NDTNetVlad` 由 `Transformer`（含 3D 空间变换网络 `STN3d`、12 维 NDT 特征卷积与多层 `nn.TransformerEncoder`）与 `NetVLADLoupe`（含 `GatingContext`）组成，将 2000 个 12 维 NDT 单元（3 维均值 + 9 维协方差展平）聚合为 256 维全局描述符；数据管线借鉴 PointNetVLAD 的 `generate_training_tuples_baseline.py` 与 `generate_test_sets.py` 生成训练元组和评测集索引，训练入口 `train.py` 使用四元组损失（`quadruplet_loss`）与 `KDTree` 难负样本挖掘，评测入口 `evaluate.py` 加载检查点并计算 Recall@N 与 Top 1% Recall。仓库采用 MIT 许可，但原始数据路径（`/home/kevin/DATA/`）与设备号均在源码中硬编码，且 `train.py` 中 `MARGIN1/MARGIN2` 与 `MARGIN_1/MARGIN_2` 命名存在不一致。
- [config.py](https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/config.py)
- [train.py](https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/train.py)
- [evaluate.py](https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/evaluate.py)
- [models/Transformer.py](https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/models/Transformer.py)

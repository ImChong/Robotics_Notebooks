# charlesq34/pointnet

> 来源归档（repo）

- **代码：** <https://github.com/charlesq34/pointnet>
- **核对快照：** [`2618f72`](https://github.com/charlesq34/pointnet/tree/2618f720d1eb8fd3277bd53057ea56431cc99a1e)
- **开放状态：** 已开源 ModelNet40 分类与 ShapeNet / S3DIS 分割的完整 TensorFlow 模型、训练及评测代码。
- **核对范围：** `train.py`、`evaluate.py`、`models/{pointnet_cls.py,pointnet_seg.py,transform_nets.py}`。
- **通读：** 已完成

## 核心入口与模块

- 分类训练与评测入口：`train.py:train()` 构建 TensorFlow 计算图，调用 `models/pointnet_cls.py:get_model()` 与 `get_loss()`（内含 `transform_nets.py` 的 `input_transform_net` `3×3`、`feature_transform_net` `64×64` 对齐与 $\|I-AA^T\|_F^2$ 正交正则损失），逐 epoch 运行 `train_one_epoch()` 与 `eval_one_epoch()`；`evaluate.py` 执行多旋转投票评测。

## 对 wiki 的映射

- [`wiki/entities/paper-rcl-ref-a6e65f34d4c161a2ba59-pointnet-deep-learning-on-point-sets-for-3d-clas.md`](../../wiki/entities/paper-rcl-ref-a6e65f34d4c161a2ba59-pointnet-deep-learning-on-point-sets-for-3d-clas.md)

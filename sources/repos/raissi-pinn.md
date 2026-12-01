# maziarraissi/PINNs · 原始论文配套代码

- **仓库：** [maziarraissi/PINNs](https://github.com/maziarraissi/PINNs)，MIT；核对提交 `932f50a2d8ef4e80d1456bbae6887a73ff5166ef`。
- **对应资料：** [期刊论文](../papers/raissi_pinn_jcp_2019.md) · [作者项目页](../sites/raissi-pinn.md)。
- **正问题入口：** [Burgers.py · 连续时间求解](https://github.com/maziarraissi/PINNs/blob/932f50a2d8ef4e80d1456bbae6887a73ff5166ef/appendix/continuous_time_inference%20%28Burgers%29/Burgers.py)；读取 `../Data/burgers_shock.mat`，从初值/边界候选抽样，并生成域内残差点；训练后输出相对 L2 误差。
- **反问题入口：** [Burgers.py · 连续时间辨识](https://github.com/maziarraissi/PINNs/blob/932f50a2d8ef4e80d1456bbae6887a73ff5166ef/appendix/continuous_time_identification%20%28Burgers%29/Burgers.py)；以可训练系数构造残差，粘性系数用指数参数化保持为正。
- **兼容性：** 原示例用 TensorFlow 1 的 Session、placeholder 和 `tf.contrib.opt`。本次核对源码，未重跑训练；原脚本不能在现行 TensorFlow 中不经移植直接运行。

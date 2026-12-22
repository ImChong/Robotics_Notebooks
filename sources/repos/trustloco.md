# TrustLoco 公开训练与校准仓库

- **类型：** repo
- **链接：** <https://github.com/ShengqianChen/TrustLoco>
- **核对提交：** [4577e8b](https://github.com/ShengqianChen/TrustLoco/tree/4577e8b0b90489a41b6d6d53b88e67a1334ce349)
- **论文：** <https://arxiv.org/abs/2612.23745v1>；[论文归档](../papers/trustloco_arxiv_2612_23745.md)
- **项目页：** <https://shengqianchen.github.io/TrustLoco/>；[网站归档](../sites/trustloco.md)
- **入库日期：** 2026-12-22

- `trustloco/__main__.py` 提供 `train`、`collect`、`calibrate`；仿真需 Isaac Gym Preview 4 和 CUDA。训练默认 4,096 环境，W&B 是可选项。
- `trustloco/config.py` 与 `simulation.py` 配置 Go2W、Warp 深度和 ParkourCTS；`legged_gym/envs/go2w/go2w.py` 定义 57 维观测顺序与腿/轮目标。
- `trustloco/vte.py` 接收 55×85 归一化深度，编码出 5×5 个 64 维归一化 patch；库匹配限同一位置。`calibration.py` 用单独校准样本估计每位置第 99.5 百分位并乘 1.05。全局阈值必须另给，库绑定对应 checkpoint，公开实现还有时间平滑。
- 本项目新增代码为 **CC BY-NC 4.0**；第三方保留各自许可。公开树未见原实验权重、校准数据或完整真机部署入口。本次为静态核对，不宣称训练复现。

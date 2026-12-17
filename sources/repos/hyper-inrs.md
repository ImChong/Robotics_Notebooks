# Hyper-INRs 官方初版组件

- **仓库：** [lulucai435/hyper-inrs](https://github.com/lulucai435/hyper-inrs) · [固定提交](https://github.com/lulucai435/hyper-inrs/tree/562adf5407091957c1700e2304ef97a56d529282)。
- **核对范围：** README、依赖、`examples/minimal_components.py`、`hypernet_core.py`、Transformer 编码器及组件测试。源文件公开，但该固定快照未见 LICENSE，不按通用开源授权解读。
- **入口与边界：** `python -m examples.minimal_components` 用随机任务嵌入演示一次更新，检查前向输出和反向梯度。完整 Hypernet 控制器、实验用目标 INR、数据配置、完整训练／评测和预训练权重在 README 中仍为待发布。未运行此入口（当前环境未装 PyTorch）。
- **论文：** [原文归档](../papers/hyper-inrs-2611-10509.md)。

# Robbyant/lingbot-navi 官方仓库

- **类型：** GitHub repository
- **代码：** <https://github.com/Robbyant/lingbot-navi>
- **核查版本：** [3036732](https://github.com/Robbyant/lingbot-navi/tree/303673236642d44c9786ad8b924b6d9b9fe56c69)
- **论文：** [论文归档](../papers/lingbot_navi_arxiv_2611_35914.md) · **项目页与开放边界：** [站点归档](../sites/lingbot-navi.md)
- **许可：** 根 LICENSE Apache-2.0；上游与场景资产按各自声明。
- **公开范围：** 推理、记忆构建、示例、数据工具、闭环基准执行；未将其表述为公开完整训练流程。

## 入口

- [examples/build_spatial_memory.py](https://github.com/Robbyant/lingbot-navi/blob/303673236642d44c9786ad8b924b6d9b9fe56c69/examples/build_spatial_memory.py)：调用 `examples.memory_builder.produce_v1_blocks`，读取 3DGS 场景、录制相机轨迹、Map 1.0 及基础模型，产出记忆与场景配置。
- [examples/demo.py](https://github.com/Robbyant/lingbot-navi/blob/303673236642d44c9786ad8b924b6d9b9fe56c69/examples/demo.py)：加载 `LingBotNavi.from_pretrained`，调用 `predict`，写出 `result.json`。坐标导航可接定位的输出；执行子命令按场景变换转到资产坐标，由 `LocalPlanner` 和 `GaussianScene` 生成运动学演示。
- [close_loop_test](https://github.com/Robbyant/lingbot-navi/tree/303673236642d44c9786ad8b924b6d9b9fe56c69/close_loop_test)：闭环评测；与 README 3DGS 运动学 demo 不等价。未运行依赖 GPU 的原版示例。

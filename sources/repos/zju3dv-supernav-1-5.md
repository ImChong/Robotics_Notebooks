# SuperNav-1.5 官方源码

- **类型：** repo
- **代码：** https://github.com/zju3dv/SuperNav/tree/main/SuperNav_v1_5
- **固定版本：** [2a9c4fb](https://github.com/zju3dv/SuperNav/tree/2a9c4fb8128d74e7c930e34aef8c38581a9e0367/SuperNav_v1_5)
- **项目页：** https://zju3dv.github.io/SuperNav-1.5/
- **论文：** https://arxiv.org/abs/2611.29912v2
- **许可：** 作者仓库采用 PRL v1.0；机构项目使用需要按上游许可登记。第三方依赖另有条款。
- **数据：** [HabitatGS-Benchmark](https://huggingface.co/datasets/yyh929/HabitatGS-Benchmark) 提供测试任务；仍需按上游准备仿真场景和推理服务。

`src/supernav/cli.py` 分派至 `stack.py`，单时段用 `supernav stack run`，成对时段用 `supernav stack run-paired`（`experiments/paired.py`）。`methods/navigation/tools/graph_memory.py` 为智能体提供节点查询、位置报告与导航工具；后端 `backends/habitat/memory_slam/runtime.py` 管理扫描、地图及沿占用图导航，`relocalize.py` 负责地图对齐。Go2 按 [Jetson 部署指南](https://github.com/zju3dv/SuperNav/blob/2a9c4fb8128d74e7c930e34aef8c38581a9e0367/SuperNav_v1_5/docs/release/en/go2.md) 使用对应驱动和传感输入。本次做静态核对，未运行仿真或连接机器人。

见[论文归档](../papers/supernav_1_5_arxiv_2611_29912.md)与[项目页归档](../sites/supernav-1-5.md)。

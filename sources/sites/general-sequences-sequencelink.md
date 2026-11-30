# General Sequences 与 SequenceLink 官方文档

- **类型：** site / 官方平台与文档
- **项目页：** https://generalsequences.com/
- **文档：** https://generalsequences.com/docs/open-source/
- **代码：** https://github.com/General-Sequences/sequence-ai
- **技术报告：** [Scaling Robot Policies over Wide-Area Networks](../papers/gs-wan-scaling-robot-policies.md)
- **核对日期：** 2026-11-30
- **核对范围：** 官方首页的部署、路由和平台边界，SequenceLink 文档入口的自托管工作流、已有策略服务集成、测量入口；固定版技术文档和源码另见仓库归档。
- **通读：** 已完成

平台首页覆盖代管推理、GPU 路由与基准评测。0.67.1 已移除旧版遥操作入口；不要将旧文档作为 0.67.2 接口使用。开源文档则把 SequenceLink 定位为可自托管的推理服务和机器人网络端，也可以仅把其中的推理或网络组件接到已有服务。自托管数据面是 Apache-2.0；托管平台客户端 `sequence-cloud` 是专有软件，尽管标准安装在支持的环境会附带它。用到第三方模型、模板、数据时各自确认权重、数据许可与部署费用。

- [固定版仓库归档](../repos/sequence-ai.md)
- [SequenceLink 详情](../../wiki/entities/sequencelink.md)

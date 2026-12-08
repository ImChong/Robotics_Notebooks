# NVIDIA Halos Outside-In Safety Blueprint｜官方源码与白皮书

- **类型：** repo（NVIDIA 官方）
- **链接：** <https://github.com/NVIDIA/halos-outside-in-safety>
- **源码快照：** `f279c6ecbe796fc14bda4cdfefbececa510bbefd`
- **复核日期：** 2026-12-08
- **核对范围：** 通读固定快照中的白皮书（Overview、Architecture、Provides / Does Not Provide）及安全声明；对照 README、部署入口、事件融合、ATL 决策实现和闭环桥接/控制器文件（含 ATL 与 Proximity 的不同处理）。未运行容器、Isaac Sim 或实体叉车。
- **通读：** 已完成
- **授权：** 仓库自有源码 Apache-2.0，第三方及容器另见其条款。
- **项目页：** [Halos for Robotics 原始资料](../sites/nvidia-halos-for-robotics.md)
- **沉淀到 wiki：** [NVIDIA Halos](../../wiki/entities/nvidia-halos.md)

## 固定源码入口

- [架构白皮书全文](https://github.com/NVIDIA/halos-outside-in-safety/blob/f279c6ecbe796fc14bda4cdfefbececa510bbefd/whitepaper/halos-outside-in-safety.md)
- [安全声明](https://github.com/NVIDIA/halos-outside-in-safety/blob/f279c6ecbe796fc14bda4cdfefbececa510bbefd/SAFETY_NOTICE.md)
- [事件整合代码](https://github.com/NVIDIA/halos-outside-in-safety/tree/f279c6ecbe796fc14bda4cdfefbececa510bbefd/safety-core/components/event-integrator)
- [ATL 决策与命令传输](https://github.com/NVIDIA/halos-outside-in-safety/tree/f279c6ecbe796fc14bda4cdfefbececa510bbefd/safety-core/decision-makers/atl)
- [闭环测试目录](https://github.com/NVIDIA/halos-outside-in-safety/tree/f279c6ecbe796fc14bda4cdfefbececa510bbefd/closed-loop-testing)

## 公开边界

固定相机观察工位，参考感知后端 VSS 发布结构化事件；蓝图的 Safety Core 聚合事件、调用应用决策并发送有界输出。仓库提供应用级接口、参考决策器和仿真测试，不提供生产合规声明、合格的感知模型与数据集或现场安全论证。蓝图中的 **Safety Core** 是应用层引擎，不能当作 **Halos Core** 操作系统基础的源码。

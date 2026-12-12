# flexiv_rdk

> 来源归档（国内具身开源全景）

- **标题：** flexiv_rdk
- **类型：** repo
- **机构：** 非夕科技
- **链接：** https://github.com/flexivrobotics/flexiv_rdk
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 非夕科技 开源项目 flexiv_rdk（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-flexiv-rdk.md`](../../wiki/entities/cn-os-flexiv-rdk.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-flexiv-rdk.md](../../wiki/entities/cn-os-flexiv-rdk.md)

## 一手资料核对

- **通读：** 已完成
- 核对日期：2026-12-12。
- 固定快照：[`159d41f`](https://github.com/flexivrobotics/flexiv_rdk/tree/159d41f)。归档通读范围为仓库 README 与以下公开示例/接口文件，不是对整个仓库或外部依赖的审计。
- [`LICENSE`](https://github.com/flexivrobotics/flexiv_rdk/blob/159d41f/LICENSE)
- [`README.md`](https://github.com/flexivrobotics/flexiv_rdk/blob/159d41f/README.md)
- [`example_py/basics3_primitive_execution.py`](https://github.com/flexivrobotics/flexiv_rdk/blob/159d41f/example_py/basics3_primitive_execution.py)
- [`example_py/utility.py`](https://github.com/flexivrobotics/flexiv_rdk/blob/159d41f/example_py/utility.py)

- 结论：示例先连接机械臂、进入可运行状态，再切换到原语执行模式，通过 `ExecutePrimitive` 提交受支持的任务；`reachedTarget` 用于判断示例等待是否结束。
- 验证边界：不能从客户端示例推断机器人内部伺服、安全认证或应用任务的实时保证。 本次未启动仿真或连接硬件。

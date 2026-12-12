# OpenLoong-Dyn-Control

> 来源归档（国内具身开源全景）

- **标题：** OpenLoong-Dyn-Control
- **类型：** repo
- **机构：** 上海人形机器人创新中心
- **链接：** https://github.com/loongOpen/OpenLoong-Dyn-Control
- **分类：** 工程与工具
- **入库日期：** 2026-09-06
- **一句话说明：** 上海人形机器人创新中心 开源项目 OpenLoong-Dyn-Control（工程与工具），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/openloong-dyn-control.md`](../../wiki/entities/openloong-dyn-control.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/openloong-dyn-control.md](../../wiki/entities/openloong-dyn-control.md)

## 固定版本一手资料复核

- **源码快照：** [4dd7a7e4](https://github.com/loongOpen/OpenLoong-Dyn-Control/tree/4dd7a7e42a9cfd588afc78f3e429998ed8a30f4e)。
- **通读：** 已完成
- **核对范围：** [README.md](https://github.com/loongOpen/OpenLoong-Dyn-Control/blob/4dd7a7e42a9cfd588afc78f3e429998ed8a30f4e/README.md)、[license](https://github.com/loongOpen/OpenLoong-Dyn-Control/blob/4dd7a7e42a9cfd588afc78f3e429998ed8a30f4e/license)、[CMakeLists.txt](https://github.com/loongOpen/OpenLoong-Dyn-Control/blob/4dd7a7e42a9cfd588afc78f3e429998ed8a30f4e/CMakeLists.txt)、[demo/walk_mpc_wbc.cpp](https://github.com/loongOpen/OpenLoong-Dyn-Control/blob/4dd7a7e42a9cfd588afc78f3e429998ed8a30f4e/demo/walk_mpc_wbc.cpp)，以覆盖本节点描述的功能边界为限；未构建、执行或连接设备。
- **许可核对：** 根 license 为 Apache-2.0；仓中捆绑的第三方库、模型和资产需分别核验来源和条款。
- **实现与复现边界：** walk_mpc_wbc 构建目标连到 demo/walk_mpc_wbc.cpp。仿真循环以 MuJoCo 推进物理，再将传感状态写入数据总线供动力学与步态计算；这个可执行程序不是青龙真机驱动。

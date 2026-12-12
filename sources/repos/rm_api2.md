# RM_API2

> 来源归档（国内具身开源全景）

- **标题：** RM_API2
- **类型：** repo
- **机构：** 睿尔曼智能
- **链接：** https://github.com/RealManRobot/RM_API2
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 睿尔曼智能 开源项目 RM_API2（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-rm-api2.md`](../../wiki/entities/cn-os-rm-api2.md)

## 开源状态

- **固定提交的许可范围：** 固定快照的根目录未见许可证；公开示例和预编译库不等于已授予再分发权。

## 对 wiki 的映射

- [wiki/entities/cn-os-rm-api2.md](../../wiki/entities/cn-os-rm-api2.md)

## 一手资料核对

- **固定快照：** [`a810b9fd`](https://github.com/RealManRobot/RM_API2/tree/a810b9fdea29e3567c5e9155794e6ef9cc17be62)。
- **核对范围：** 仓库 README 及下列已核对文件，范围限本文所述入口、公开调用链和许可；较大实现文件仅核对相关接口和分支。未执行源码或连接硬件。
- **通读：** 已完成
- [`README.md`](https://github.com/RealManRobot/RM_API2/blob/a810b9fdea29e3567c5e9155794e6ef9cc17be62/README.md)
- [`Python/Robotic_Arm/rm_robot_interface.py`](https://github.com/RealManRobot/RM_API2/blob/a810b9fdea29e3567c5e9155794e6ef9cc17be62/Python/Robotic_Arm/rm_robot_interface.py)
- [`Demo/RMDemo_Python/RMDemo_SimpleProcess/src/core/demo_simple_process.py`](https://github.com/RealManRobot/RM_API2/blob/a810b9fdea29e3567c5e9155794e6ef9cc17be62/Demo/RMDemo_Python/RMDemo_SimpleProcess/src/core/demo_simple_process.py)
- [`Demo/RMDemo_Python/RMDemo_SimpleProcess/src/main.py`](https://github.com/RealManRobot/RM_API2/blob/a810b9fdea29e3567c5e9155794e6ef9cc17be62/Demo/RMDemo_Python/RMDemo_SimpleProcess/src/main.py)

- **源码要点：** Python 示例先初始化线程模式、创建句柄并读取型号和版本，再按型号选取示教点，经 ctypes 路径调用预编译接口。
- **验证边界：** 本次仅核对示例和 Python 包装；厂商二进制内部、控制器协议及跨机型实时性没有验证。

# dex1_1_service

> 来源归档

- **核对范围：** ced3216290bb22dae356213993786beeaa7143ab，README.md、main.cpp、include/serialPort/SerialPort.h 和 Motor SDK 公共头文件；核对设备探测、ID 到左右侧映射、命令超时、DDS 发布。随仓 Motor SDK 库为预编译产物。本次为静态核对。
- **通读：** 已完成
- **标题：** dex1_1_service
- **类型：** repo
- **来源：** unitreerobotics（Unitree 官方 GitHub 组织）
- **链接：** https://github.com/unitreerobotics/dex1_1_service
- **星标（截至 2026-07-24）：** ~19
- **最近推送：** 2026-07-08
- **主要语言：** C++
- **分类：** 灵巧手 Serial↔DDS 服务
- **入库日期：** 2026-07-24
- **一句话说明：** Unitree Dex1-1 灵巧手 Serial↔DDS 服务。
- **沉淀到 wiki：** 是 → [`wiki/entities/unitree-dexterous-hand-services.md`](../../wiki/entities/unitree-dexterous-hand-services.md)
- **组织地图：** [`sources/repos/unitree.md`](unitree.md)

---

## README 要点（编译自上游）

- [固定版本](https://github.com/unitreerobotics/dex1_1_service/tree/ced3216290bb22dae356213993786beeaa7143ab)。单电机按侧分别发布；周期循环把关节侧命令换算为电机侧，超时时进入 BRAKE。
- （README 要点见上游仓库）

## 开源状态

- **已开源**：公开 GitHub 仓库（unitreerobotics/dex1_1_service）。


## 对 wiki 的映射

- 实体页：[`wiki/entities/unitree-dexterous-hand-services.md`](../../wiki/entities/unitree-dexterous-hand-services.md)
- 组织枢纽：[`wiki/entities/unitree.md`](../../wiki/entities/unitree.md)

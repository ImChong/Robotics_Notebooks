# dfx_inspire_service

> 来源归档

- **核对范围：** d6c4eae9bc959990bf87c262f29f62142519e923，README.md、inspire_h1.cpp、inspire_g1.cpp、include/inspire.h、include/SerialPort.h 与 example/hand_example.cpp；核对两种接线、右手在前的 12 电机数组、位置指令和反馈。本次为静态核对。
- **通读：** 已完成
- **标题：** dfx_inspire_service
- **类型：** repo
- **来源：** unitreerobotics（Unitree 官方 GitHub 组织）
- **链接：** https://github.com/unitreerobotics/dfx_inspire_service
- **星标（截至 2026-07-24）：** ~49
- **最近推送：** 2025-09-11
- **主要语言：** C++
- **分类：** 灵巧手 Serial↔DDS 服务
- **入库日期：** 2026-07-24
- **一句话说明：** Inspire RH56DFX 灵巧手控制器（Serial↔DDS）。
- **沉淀到 wiki：** 是 → [`wiki/entities/unitree-dexterous-hand-services.md`](../../wiki/entities/unitree-dexterous-hand-services.md)
- **组织地图：** [`sources/repos/unitree.md`](unitree.md)

---

## README 要点（编译自上游）

- [固定版本](https://github.com/unitreerobotics/dfx_inspire_service/tree/d6c4eae9bc959990bf87c262f29f62142519e923)。H1 共用一根串口并以 ID 区分左右手；G1 每手一根串口。默认 DDS 频道为 rt/inspire/cmd 与 rt/inspire/state。
- （README 要点见上游仓库）

## 开源状态

- **已开源**：公开 GitHub 仓库（unitreerobotics/dfx_inspire_service）。


## 对 wiki 的映射

- 实体页：[`wiki/entities/unitree-dexterous-hand-services.md`](../../wiki/entities/unitree-dexterous-hand-services.md)
- 组织枢纽：[`wiki/entities/unitree.md`](../../wiki/entities/unitree.md)

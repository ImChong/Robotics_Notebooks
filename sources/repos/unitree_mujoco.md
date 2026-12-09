# unitree_mujoco

> 来源归档

- **核对范围：** 固定 [1eb6642e](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d)：完整 readme.md；C++ main.cc、param.h、unitree_sdk2_bridge.h 及 Python 启动/桥接代码。未启动仿真器或 DDS。
- **通读：** 已完成
- **标题：** unitree_mujoco
- **类型：** repo
- **来源：** unitreerobotics（Unitree 官方 GitHub 组织）
- **链接：** https://github.com/unitreerobotics/unitree_mujoco
- **星标（截至 2026-07-24）：** ~1097
- **最近推送：** 2026-06-08
- **主要语言：** C++
- **分类：** 仿真与模型
- **入库日期：** 2026-07-24
- **一句话说明：** 官方 MuJoCo 仿真与 Sim2Sim 验证仓，RL 策略落地前常用中间验证环。
- **沉淀到 wiki：** 是 → [`wiki/entities/unitree-mujoco.md`](../../wiki/entities/unitree-mujoco.md)
- **组织地图：** [`sources/repos/unitree.md`](unitree.md)

---

## README 要点（编译自上游）

- simulate: Simulator implemented based on unitreesdk2 and mujoco (C++, recommended)
- simulatepython: Simulator implemented based on unitreesdk2python and mujoco (Python)
- unitreerobots: MJCF description files for robots supported by unitreesdk2
- terraintool: Tool for generating terrain in simulation scenarios
- example: Example programs

## 开源状态

- **已开源**：公开 GitHub 仓库（unitreerobotics/unitree_mujoco）。


## 对 wiki 的映射

- 实体页：[`wiki/entities/unitree-mujoco.md`](../../wiki/entities/unitree-mujoco.md)
- 组织枢纽：[`wiki/entities/unitree.md`](../../wiki/entities/unitree.md)

## 2026-12-09 核对补记

C++ 主线程运行渲染，物理线程步进，桥接线程选择消息族。AS2 与 G1/H1-2 使用 HG；SportModeState 在仿真中保留用于分析，不代表高层模式被实现。

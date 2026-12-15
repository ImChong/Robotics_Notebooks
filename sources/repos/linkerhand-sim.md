# linkerhand-sim

> 来源归档（国内具身开源全景）

- **核对范围：** 官方归档 b21e9faa6078288a18311c351fc871371c784063 的顶层 README、许可证与五个变体的 README；核对 ROS 1 MuJoCo launch、Python 主循环、消息话题和模型映射。
- **通读：** 已完成
- **标题：** linkerhand-sim
- **类型：** repo
- **机构：** 灵心巧手
- **迁移地址：** https://github.com/linker-bot/linkerhand-sim（当前克隆返回 Repository not found）
- **原厂归档：** [linkerbotai/linker_hand_sim](https://github.com/linkerbotai/linker_hand_sim/tree/b21e9faa6078288a18311c351fc871371c784063)，README 顶部明确记载迁移。该归档许可证为 Apache-2.0。
- **分类：** 移动操作
- **入库日期：** 2026-09-06
- **一句话说明：** 灵心巧手 开源项目 linkerhand-sim（移动操作），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-linkerhand-sim.md`](../../wiki/entities/cn-os-linkerhand-sim.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-linkerhand-sim.md](../../wiki/entities/cn-os-linkerhand-sim.md)

## 归档运行入口

Isaac Gym 为独立 Python/Qt 页面和 URDF。MuJoCo 分 ROS Noetic 与 ROS 2 Jazzy；PyBullet 也分两套 ROS。ROS 1 MuJoCo 启动文件绑定 `scripts/linker_hand.py`，加载对应手型 XML 并用 `utils/mapping.py` 把消息映射到关节目标。读码版本以原厂归档提交为准。

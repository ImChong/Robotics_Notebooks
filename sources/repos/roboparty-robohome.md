# RoboHome 官方代码 / Official scene-generation source

- **仓库：** [Roboparty/RoboHome @ efcdac1](https://github.com/Roboparty/RoboHome/tree/efcdac134940671bcfcd8675af619d88aa3fbc87)，核查于 2026-12-03。README 记载场景生成代码于 12 月 1 日发布。
- **读取入口：** [README](https://github.com/Roboparty/RoboHome/blob/efcdac134940671bcfcd8675af619d88aa3fbc87/README.md)，[使用文档](https://github.com/Roboparty/RoboHome/blob/efcdac134940671bcfcd8675af619d88aa3fbc87/USAGE.md)，[公开 launcher](https://github.com/Roboparty/RoboHome/blob/efcdac134940671bcfcd8675af619d88aa3fbc87/scene_workflow.py)，[子命令分发](https://github.com/Roboparty/RoboHome/blob/efcdac134940671bcfcd8675af619d88aa3fbc87/src/scene_workflow.py)。
- **发布与许可证：** 场景生成实现由 Apache-2.0 许可；外部素材、目录及派生场景按各资产条款。仓内含 5 个手工示例户型、纹理和背景，不含外部家具库或生成场景集合；未核实论文的完整轨迹库和专家程序发布。场景流程会保存机器人任务说明，不执行论文任务。
- **运行边界：** 目标 Ubuntu 22.04；监督进程 Python 3.10，原生 rootfs Python 3.11，Blender 5.2.1 LTS。完整布置需家具库、带 receipt 的资产池及碰撞映射；图像户型才需要本地 Qwen3-VL。CLI 的 `export-sim` 与 `simulate` 是场景导出与模拟功能，不等于发布轨迹生成代码。未执行 Blender、Isaac Sim 或策略。
- **关联：** [Party OS](https://github.com/Roboparty/Party_OS) README 将 RoboHome 列为 Infra 的数据生成项目；[RoboParty Lab](https://lab.roboparty.com/) 是研发门户。它们不替代 RoboHome 源码，也不将 Party OS 仓的许可证套到 RoboHome。

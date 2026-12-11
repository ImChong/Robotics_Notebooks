# CoppeliaSim

> 官方仓库核对；早期 HMI 策展条目保留为检索线索。

- **标题：** CoppeliaSim
- **类型：** repo
- **技术路线分组：** 工程与实机部署
- **链接：** https://github.com/CoppeliaRobotics/coppeliaSimLib
- **入库日期：** 2026-07-30
- **一句话说明：** 通过场景对象脚本、远程API和多物理后端组织机器人任务，能够快速组合机械臂、传感器与交互物体；其可编程场景层是RLBench等多任务操作环境的基础，也便于做流程型原型。
- **开源状态（据主表）：** 已开源（以官方仓库 README 为准）
- **策展入口：** [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)
- **沉淀到 wiki：** 是 → [`wiki/entities/coppeliasim.md`](../../wiki/entities/coppeliasim.md)

- **一手来源：** [CoppeliaRobotics/coppeliaSimLib 固定版本](https://github.com/CoppeliaRobotics/coppeliaSimLib/tree/d9136e0dd6022344f37640f85d2d0a4b3219e997)。
- **通读：** 已完成
- **核对范围：** 所列 README、许可和与页面时序直接相关的代码路径，未对整个仓库或依赖做审计。核心库根许可 GPL-3.0-or-later，以各文件与子目录的适用许可为准。核心库无 README；原理以 [官方 Simulation 手册](https://manual.coppeliarobotics.com/en/simulation.htm) 和固定的宿主步进入口核对，不包括商业发行全部组件。
- **核对路径：** [license.txt](https://github.com/CoppeliaRobotics/coppeliaSimLib/blob/d9136e0dd6022344f37640f85d2d0a4b3219e997/license.txt)、[CMakeLists.txt](https://github.com/CoppeliaRobotics/coppeliaSimLib/blob/d9136e0dd6022344f37640f85d2d0a4b3219e997/CMakeLists.txt)、[sourceCode/interfaces/sim.cpp](https://github.com/CoppeliaRobotics/coppeliaSimLib/blob/d9136e0dd6022344f37640f85d2d0a4b3219e997/sourceCode/interfaces/sim.cpp)、[sourceCode/interfaces/simInternal.cpp](https://github.com/CoppeliaRobotics/coppeliaSimLib/blob/d9136e0dd6022344f37640f85d2d0a4b3219e997/sourceCode/interfaces/simInternal.cpp)、[sourceCode/various/app.cpp](https://github.com/CoppeliaRobotics/coppeliaSimLib/blob/d9136e0dd6022344f37640f85d2d0a4b3219e997/sourceCode/various/app.cpp)、[sourceCode/mainContainers/sceneContainers/simulation.cpp](https://github.com/CoppeliaRobotics/coppeliaSimLib/blob/d9136e0dd6022344f37640f85d2d0a4b3219e997/sourceCode/mainContainers/sceneContainers/simulation.cpp)。
- **验证边界：** 仅静态检查；未运行外部程序、基准或机器。

## 为什么值得保留

主表将该项列为人形运动智能六条路线之一的工程/研究入口；本库为其建立独立详情节点，便于选型与交叉引用，而不镜像主表全文。

## 对 wiki 的映射

- [CoppeliaSim](../../wiki/entities/coppeliasim.md)
- [Humanoid Motion Intelligence](../../wiki/entities/humanoid-motion-intelligence.md)

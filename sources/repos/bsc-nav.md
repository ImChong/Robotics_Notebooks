# BSC-Nav（类脑结构化空间记忆导航） 官方代码

- **类型：** GitHub 仓库
- **仓库：** <https://github.com/Heathcliff-saku/BSC-Nav>
- **核查 commit：** `ad4c544f7d1feb980ffad33d4eefa8ad2e39fad0`
- **许可证：** sim 分支未见独立 LICENSE，代码公开不等于授权开源；正式论文 CC BY-NC-ND 4.0
- **论文：** <https://arxiv.org/abs/2508.17198>
- **项目页：** <https://www.nature.com/articles/s41467-026-74358-5>
- **核查日期：** 2026-12-25
- **核对范围：** 官方 README、目录树与上述关键入口源码的调用关系，不运行外部脚本。
- **通读：** 已完成

## 复现入口与边界

sim 分支 create_memory_for_dataset.py 调用 VoxelTokenMemory 建立布局，objnav_benchmark.py/BSCAgent.py 的 GESObjectNavRobot.working_memory_retrival、long_term_memory_retrival、execute_path、handle_succeed_check 对应候选检索、路径执行和目标核验。phy 分支 467466ef685d9b31f5a4f95f20fe9d69baf8f400 README 已公开完整部署说明：AgileX Ranger-mini 3.0、D435i、RTX4090；先遥控建地图与采集 RGB-D/pose，再用 memory_creater.PhysicalCognitiveMapBuilder 构建并保存、Agent_client.py 加载 NavAgent 在线执行。核对 Agent.py、Agent_client.py、lowlevel.py、memory_creater.py；底层导航通过 RobotNavigationController.nav_to_point 调用 HTTP run_realtime_task，非仓库实现求解器。sim README 的 TODO 滞后。没有实际硬件运行。

## 关联资料

- [论文](../papers/bsc_nav_arxiv_2508_17198.md)
- [项目页](../sites/bsc-nav.md)
- [知识节点](../../wiki/entities/paper-bsc-nav.md)

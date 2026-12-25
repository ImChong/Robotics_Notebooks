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

sim 分支 create_memory_for_dataset.py 调用 VoxelTokenMemory 建立布局，objnav_benchmark.py/BSCAgent.py 的 GESObjectNavRobot.working_memory_retrival、long_term_memory_retrival、execute_path、handle_succeed_check 对应候选检索、路径执行和目标核验。真实分支 phy（467466ef685d9b31f5a4f95f20fe9d69baf8f400）可见，README 仍标注物理环境导航和移动操作复现说明 TODO；外部模型、场景数据、云 API 密钥需要自行配置，未实际运行。

## 关联资料

- [论文](../papers/bsc_nav_arxiv_2508_17198.md)
- [项目页](../sites/bsc-nav.md)
- [知识节点](../../wiki/entities/paper-bsc-nav.md)

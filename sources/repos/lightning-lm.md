# Lightning-LM 原始资料归档 | Upstream Source Record

- **标题：** Lightning-LM / Lightning-Speed Lidar Localization and Mapping
- **类型：** repo
- **维护者：** gaoxiang12（官方仓库 owner）
- **链接：** https://github.com/gaoxiang12/lightning-lm
- **原文：** https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/README_CN.md
- **英文文档：** https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/README.md
- **核对版本：** `e692c4c0d418831dffa61ec56c74965d87b84459`（master，2026-12-17）
- **核对范围：** 中文 README 的模块、更新、编译、数据、在线/离线运行及重建实验；对照 Oxford Spires 结果表、建图与定位入口、地图保存和 TF 开关。未运行上游程序。
- **通读：** 已完成
- **公开状态：** 代码与配置公开，项目级许可未核实；根目录无 LICENSE，[包清单](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/package.xml)仍留占位。
- **知识节点：** [Lightning-LM](../../wiki/entities/lightning-lm.md)

## 源码与实验索引

- [建图系统](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/src/core/system/slam.cc)：关键帧、可选回环、分块导出及离线 3DGS。
- [定位器](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/src/core/localization/lidar_loc/lidar_loc.cc)：NDT 以及静态/动态地图层的加载配置。
- [CPU / GPU 构建开关](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/CMakeLists.txt)与[构建脚本](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/scripts/build_ros2_gs3d.sh)。
- [Oxford Spires 评测](https://github.com/gaoxiang12/lightning-lm/blob/e692c4c0d418831dffa61ec56c74965d87b84459/results/oxford_spires_4seq_benchmark_20261210.md)：同序列新视角与训练视角分开，不是定位精度测试。

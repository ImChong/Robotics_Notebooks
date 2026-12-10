# i2Nav-WHU/OB_GINS：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/i2Nav-WHU/OB_GINS
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`CMakeLists.txt`、`config/ob_gins.yaml` 与主入口源码 `src/ob_gins.cc`（提交 `e96c69ae84`）。
- **通读：** 已完成
- **核对的提交：** `e96c69ae84d09f0e8c1c69bdd9323eaec020db86`
- **README：** https://github.com/i2Nav-WHU/OB_GINS/blob/e96c69ae84d09f0e8c1c69bdd9323eaec020db86/README.md
- **维护方短描述：** An Optimization-Based GNSS/INS Integrated Navigation System
- **文档段落：** 入门指引、部署或推理说明、数据入口说明
- **核对结论：** OB_GINS 是武汉大学多源智能导航实验室（i2Nav Group）开源的基于因子图/滑动窗口优化的 GNSS/INS（及可选里程计 ODO）组合导航系统。工程基于 C++17 与 CMake 构建，外部依赖 Ceres Solver（2.0.0/2.1.0）、Eigen3（3.3.7~3.3.9）与 `yaml-cpp`，并在 `src/thirdparty/abseil-cpp` 内置 Abseil。主程序 `src/ob_gins.cc` 读取 YAML 配置与 GNSS/IMU 文本数据，按 1 秒积分节点推进四种可选抽象 IMU 预积分模型（是否考虑地球自转补偿、是否融合里程计），在 Ceres 中联合构建 `PoseManifold`、`GnssFactor`（含 Huber 核与基于卡方检验的可选抗差重加权）、`PreintegrationFactor`、`ImuErrorFactor` 与滑窗边缘化先验 `MarginalizationFactor`，最终输出导航结果 `OB_GINS_TXT.nav` 与 IMU 误差文件 `OB_GINS_IMU_ERR.bin`。源码采用 GPL-3.0 协议开源，README 说明商业使用需另行联系作者授权。本次核对仅基于静态源码与配置读取，未执行本地编译或数据集实测。
- [README.md](https://github.com/i2Nav-WHU/OB_GINS/blob/e96c69ae84d09f0e8c1c69bdd9323eaec020db86/README.md)
- [CMakeLists.txt](https://github.com/i2Nav-WHU/OB_GINS/blob/e96c69ae84d09f0e8c1c69bdd9323eaec020db86/CMakeLists.txt)
- [src/ob_gins.cc](https://github.com/i2Nav-WHU/OB_GINS/blob/e96c69ae84d09f0e8c1c69bdd9323eaec020db86/src/ob_gins.cc)
- [config/ob_gins.yaml](https://github.com/i2Nav-WHU/OB_GINS/blob/e96c69ae84d09f0e8c1c69bdd9323eaec020db86/config/ob_gins.yaml)

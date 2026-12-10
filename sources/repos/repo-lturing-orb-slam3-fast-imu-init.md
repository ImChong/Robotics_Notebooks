# lturing/ORB_SLAM3_FAST_IMU_INIT：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/lturing/ORB_SLAM3_FAST_IMU_INIT
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `c41ce96ee3477c7da72e4ee7ac5a0badd0e7161c` 下的 `README.md`、`LICENSE`、`CMakeLists.txt`、`src/ImuInitializer.cc`、`src/LocalMapping.cc`、`Examples/Monocular-Inertial/EuRoC.yaml` 与 `evaluation/evaluate_ate_scale.py`。
- **通读：** 已完成
- **核对的提交：** `c41ce96ee3477c7da72e4ee7ac5a0badd0e7161c`
- **README：** https://github.com/lturing/ORB_SLAM3_FAST_IMU_INIT/blob/c41ce96ee3477c7da72e4ee7ac5a0badd0e7161c/README.md
- **文档段落：** 评测说明、部署或推理说明
- **核对结论：** 该仓库基于 ORB-SLAM3 v1.0（GPL-3.0）改造，旨在缩短原版 ORB-SLAM3 至少 15 秒且易失败的 IMU 初始化阶段，集成 SenseTime 开源的 `vig_init`（Apache-2.0，`src/ImuInitializer.cc`）与解析式 `imu_initialization`（`include/methods.h`，依赖 Ceres Solver）两种快速初始化算法。`CMakeLists.txt` 在 C++14、OpenCV 4.4、Eigen3、Pangolin 基础上新增了 `Ceres` 依赖与 `ImuInitializer.cc`、`polynomial.cc` 等编译单元；运行时通过配置项 `IMU.IMUMethod`（`0` 为原生 ORB-SLAM3，`1` 为 `vig_init`，`2` 为 `imu_initialization`）在 `LocalMapping::InitializeIMU` 内分发求解，并通过 `mono_inertial_euroc` / `stereo_inertial_euroc` 与 `evaluation/evaluate_ate_scale.py` 进行轨迹精度评测。

## 已核对的关键文件

- [README.md](https://github.com/lturing/ORB_SLAM3_FAST_IMU_INIT/blob/c41ce96ee3477c7da72e4ee7ac5a0badd0e7161c/README.md)
- [CMakeLists.txt](https://github.com/lturing/ORB_SLAM3_FAST_IMU_INIT/blob/c41ce96ee3477c7da72e4ee7ac5a0badd0e7161c/CMakeLists.txt)
- [src/ImuInitializer.cc](https://github.com/lturing/ORB_SLAM3_FAST_IMU_INIT/blob/c41ce96ee3477c7da72e4ee7ac5a0badd0e7161c/src/ImuInitializer.cc)
- [src/LocalMapping.cc](https://github.com/lturing/ORB_SLAM3_FAST_IMU_INIT/blob/c41ce96ee3477c7da72e4ee7ac5a0badd0e7161c/src/LocalMapping.cc)

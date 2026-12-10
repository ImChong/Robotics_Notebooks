# boxuLibrary/drt-vio-init：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/boxuLibrary/drt-vio-init
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `fb0ac8d3fc4d9f683888565882838b6f1c330435` 下的 `README.md`、`LICENSE`、`CMakeLists.txt`、`app/main.cpp`、`include/initMethod/drtLooselyCoupled.h` 与 `include/initMethod/drtTightlyCoupled.h`。
- **通读：** 已完成
- **核对的提交：** `fb0ac8d3fc4d9f683888565882838b6f1c330435`
- **README：** https://github.com/boxuLibrary/drt-vio-init/blob/fb0ac8d3fc4d9f683888565882838b6f1c330435/README.md
- **维护方短描述：** The official repository of our CVPR2023 paper "A Rotation-Translation-Decoupled Solution for Robust and Efficient Visual-Inertial Initializa…
- **文档段落：** 入门指引
- **核对结论：** 该仓库为 CVPR 2023 论文 *A Rotation-Translation-Decoupled Solution for Robust and Efficient Visual-Inertial Initialization* 的官方 C++（GPL-3.0）实现，旨在无需同步重建三维路标点云的前提下解耦旋转与平移估计以实现高效鲁棒的单目视觉-惯性初始化。`CMakeLists.txt` 将相机模型编译为 `camera_model` 库、将特征跟踪/IMU 预积分/初始化求解器编译为 `MyVio` 库，并生成 CLI 可执行文件 `run_euroc`（对应 `app/main.cpp`）。运行时按 `drtTightly` 或 `drtLoosely` 模式读取 `../config/euroc.yaml` 下的 EuRoC 单目图像与 IMU 数据滑窗片段（10 个关键帧窗口），在 `checkAccError()` 通过后调用 `pDrtVioInit->process()` 并对照真值计算尺度、位姿、旋转、重力与陀螺零偏误差写入 `../result/`。

## 已核对的关键文件

- [CMakeLists.txt](https://github.com/boxuLibrary/drt-vio-init/blob/fb0ac8d3fc4d9f683888565882838b6f1c330435/CMakeLists.txt)
- [app/main.cpp](https://github.com/boxuLibrary/drt-vio-init/blob/fb0ac8d3fc4d9f683888565882838b6f1c330435/app/main.cpp)
- [include/initMethod/drtLooselyCoupled.h](https://github.com/boxuLibrary/drt-vio-init/blob/fb0ac8d3fc4d9f683888565882838b6f1c330435/include/initMethod/drtLooselyCoupled.h)
- [include/initMethod/drtTightlyCoupled.h](https://github.com/boxuLibrary/drt-vio-init/blob/fb0ac8d3fc4d9f683888565882838b6f1c330435/include/initMethod/drtTightlyCoupled.h)

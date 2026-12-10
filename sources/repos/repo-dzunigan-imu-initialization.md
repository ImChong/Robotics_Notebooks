# dzunigan/imu_initialization：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/dzunigan/imu_initialization
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `321c939db83830fb5b8f6ef75d4450f58e2fa33e` 下的 `README.md`、`LICENSE`、`CMakeLists.txt`、`include/methods.h` 与 `src/experiment01.cc`。
- **通读：** 已完成
- **核对的提交：** `321c939db83830fb5b8f6ef75d4450f58e2fa33e`
- **README：** https://github.com/dzunigan/imu_initialization/blob/321c939db83830fb5b8f6ef75d4450f58e2fa33e/README.md
- **维护方短描述：** Implementation of "An Analytical Solution to the IMU Initialization Problem for Visual-Inertial Systems"
- **文档段落：** 入门指引
- **核对结论：** 该仓库是论文 *An Analytical Solution to the IMU Initialization Problem for Visual-Inertial Systems*（arXiv:2103.03389）的 C++11（GPL-3.0）官方实现，提供基于解析解的视觉-惯性系统 IMU 初始化求解器及其对比基准。`CMakeLists.txt` 依赖 Boost、Ceres Solver 2.0.0、Eigen3、Gflags 与 Glog，编译生成 `experiment01`、`experiment01c` 与 `experiment02` 三个实验可执行文件。核心算法声明于 `include/methods.h`（包括 `gyroscope_only`、`analytic_accelerometer`、`iterative` 与 `mqh_accelerometer`），IMU 预积分模块适配自 ORB-SLAM3（`src/imu_preintegration.cc`），`src/experiment01.cc` 负责读取数据集与真值序列、分段执行各初始化方法并导出误差 CSV 文件。

## 已核对的关键文件

- [CMakeLists.txt](https://github.com/dzunigan/imu_initialization/blob/321c939db83830fb5b8f6ef75d4450f58e2fa33e/CMakeLists.txt)
- [include/methods.h](https://github.com/dzunigan/imu_initialization/blob/321c939db83830fb5b8f6ef75d4450f58e2fa33e/include/methods.h)
- [src/experiment01.cc](https://github.com/dzunigan/imu_initialization/blob/321c939db83830fb5b8f6ef75d4450f58e2fa33e/src/experiment01.cc)

# ov2slam/ov2slam：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ov2slam/ov2slam
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `72228fb7b0f117bcb99ce62d68a046fd5c24052e` 提交下的 `README.md`、`CMakeLists.txt`、`package.xml`、`include/estimator.hpp`、`src/ov2slam_node.cpp` 与 `src/ov2slam.cpp`。
- **通读：** 已完成
- **核对的提交：** `72228fb7b0f117bcb99ce62d68a046fd5c24052e`
- **README：** https://github.com/ov2slam/ov2slam/blob/72228fb7b0f117bcb99ce62d68a046fd5c24052e/README.md
- **维护方短描述：** OV²SLAM is a Fully Online and Versatile Visual SLAM for Real-Time Applications
- **文档段落：** Overview、Related Paper、License、Prerequisites (ROS / Eigen3 / OpenCV / Ceres / Sophus / iBoW-LCD)
- **核对结论：** 该仓库（GPL-3.0 许可，v1.0.6）为 ONERA 开源的全在线实时单目/双目视觉 SLAM 系统（ROS 1 `catkin` 构建，另于说明中提及存在 `ros2` 分支），集成 OpenCV 3/4、Eigen3、Sophus、Ceres Solver、可选 OpenGV 与内嵌在线词袋回环库 `Thirdparty/ibow_lcd`（无需离线预训练词典）。系统节点 `ov2slam_node` 解析 YAML 参数后启动 `SlamManager::run()` 与图像同步线程 `SensorsGrabber::sync_process()`，串联 Lucas-Kanade 光流前端跟踪（`VisualFrontEnd`）、关键帧建图与锚定逆深度局部 BA（`Mapper` / `Estimator`）以及在线回环检测（`LoopCloser`）。
- [README.md](https://github.com/ov2slam/ov2slam/blob/72228fb7b0f117bcb99ce62d68a046fd5c24052e/README.md)
- [CMakeLists.txt](https://github.com/ov2slam/ov2slam/blob/72228fb7b0f117bcb99ce62d68a046fd5c24052e/CMakeLists.txt)
- [src/ov2slam_node.cpp](https://github.com/ov2slam/ov2slam/blob/72228fb7b0f117bcb99ce62d68a046fd5c24052e/src/ov2slam_node.cpp)
- [src/ov2slam.cpp](https://github.com/ov2slam/ov2slam/blob/72228fb7b0f117bcb99ce62d68a046fd5c24052e/src/ov2slam.cpp)

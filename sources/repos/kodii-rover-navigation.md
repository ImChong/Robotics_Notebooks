# KodII-rover · 视觉导航源码

- **类型：** 官方代码与运行入口
- **入口：** [KodII-rover](https://github.com/KodII-rover)，由[车队项目页](../sites/kodii-rover-navigation.md)与[论文 v2](../papers/kodii-rover-navigation.md)共同指向
- **核对日期：** 2026-12-22
- **主仓许可：** 下表六个 KodII-rover 仓库根目录均有 MIT LICENSE，另附 Russian Open License。各第三方组件和另列的跨仓依赖按各自声明核对。
- **版本边界：** 下表锁定的是本次阅读的公开提交。论文 §2 说明 2025 年试验部署时的精确提交和软件包版本未归档。

| 核对的源码快照 | 入口与职责 |
| --- | --- |
| [MSUROVERTEAM-SLAM](https://github.com/KodII-rover/MSUROVERTEAM-SLAM/tree/adb9a5f9c1061a74a870fe99bc72006832fea85d) | docs/Manual-SLAM.md 记录 ros2 launch eureka_navigation nav2tune.launch.py 和 ros2 launch eureka_bt strategy.launch.py。已读这两个 launch、localization.launch.py、nav2.yaml、eureka_bt 的 main.cpp、tree.xml、目标和转向节点，以及 C++ BasicNavigator。仓内还有 eureka_simulation。 |
| [MSUROVERTEAM-CV](https://github.com/KodII-rover/MSUROVERTEAM-CV/tree/cfff4ed4dc295cc2cfa86d1d8fecf90f86f096ab) | docs/Manual-CV.md 的 python3 example_basic.py 调用 eureka_nav_lib.py 做单机检测。仓内 nav_simple_cv.py 是 ROS 2 入口，用 NavigationDetector 处理 /arena_camera/images，发布 navigation_detection；旧的 nav_simple.py 是直接输出运动指令的示例。 |
| [MSUROVERTEAM-PID-P](https://github.com/KodII-rover/MSUROVERTEAM-PID-P/tree/776c0a2df6471b1e3b427f408f71d2039d099b85) | controller.xml 注册 nav2_eureka_controller::Controller；src/controller.cpp 的 computeVelocityCommands 调用 src/pid.cpp 的跟踪计算。 |
| [MSUROVERTEAM-DC-ROS2](https://github.com/KodII-rover/MSUROVERTEAM-DC-ROS2/tree/219f444bb2d018cf6d69c8901f2f72145d8bf1cc) | 以包内文件为准，ros2 launch eureka_movement_2 eureka_movement_usb_launch.py 启动 ackermann_3 和 usb_movement_2。确认转向几何的 cmd_vel 输入、dc_commands 和 stepper_commands 输出，以及串口驱动的 wheel_states 反馈。 |
| [MSUROVERTEAM-DC-STM32](https://github.com/KodII-rover/MSUROVERTEAM-DC-STM32/tree/44b6571dcc5a24069999017b94aac933f42a3e27) | EUREKA_DC_DISC_5.0 是 STM32CubeIDE 工程，Core/Src/main.c 初始化 PWM、计时和执行器，运行板载控制。 |
| [MSUROVERTEAM-IMU](https://github.com/KodII-rover/MSUROVERTEAM-IMU/tree/14418507fa7c31be674c1aaf5dd27e8017c02186) | eureka_imuwt901 的 wt901_wit.launch.py 启动 WT901 驱动，由 localization.launch.py 引用。 |

## 另行引入的依赖与接口

- [eureka_camera_2](https://github.com/andreyalex1/eureka_camera_2/tree/51aaee5adab3d3232a7811dff43994638649d1c4) 是导航手册指向的 D435i 封装。已核对 eureka_navcam_launch.py，package.xml 许可仍为占位。
- [eureka_inverse](https://github.com/codhuck/eureka_inverse/tree/b793981d152a85d1bb28a68906df14d1698cf46b) 由论文通讯作者公开，包名和接口与 nav2tune.launch.py 以及 eureka_navigation/readme.md 所述一致。src/main.cpp 订阅 /custom_cmd_vel，将角速度除以线速度并滤波后发布 /cmd_vel。此公开实现未给零线速度单设分支，package.xml 许可仍为占位。
- [eureka_arena_camera_node](https://github.com/andreyalex1/eureka_arena_camera_node/tree/c9b93b73df84b35e09ef950e9f44f5d21f5db149) 包含 arena_camera.launch.py，默认影像话题与 CV 入口一致，package.xml 标记 MIT。相机运行依赖 Lucid Arena SDK。
- **检测话题对接：** 公开 CV 节点发布 navigation_detection，eureka_bt 的 Goal_pose 与 Turn_inside 固定订阅 /arrow_detection。双方使用 JointState，name 为类别及方向，position、velocity、effort 分别承载米、度和置信度。若混用这两份公开快照，需显式对齐话题。未核实 2025 年现场如何对接。
- **运行边界：** 已核对入口与跨仓源码，未连接真车或执行 ROS 2 联调。评估权重、数据及模型卡口径见[数据集](../datasets/kodii-rover-navigation.md)和[模型归档](../models/kodii-rover-yolov8n.md)。

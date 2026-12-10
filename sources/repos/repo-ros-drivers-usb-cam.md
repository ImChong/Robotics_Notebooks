# ros-drivers/usb_cam：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/ros-drivers/usb_cam
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `772b25f4e2e8f94f54501a32d36c3bffca56141d` 提交下的 `README.md`、`LICENSE`、`CONTRIBUTING.md`、`CMakeLists.txt`、`package.xml`、`include/usb_cam/usb_cam.hpp`、`include/usb_cam/usb_cam_node.hpp`、`src/usb_cam_node.cpp` 与 `launch/camera.launch.py`。
- **通读：** 已完成
- **核对的提交：** `772b25f4e2e8f94f54501a32d36c3bffca56141d`
- **README：** https://github.com/ros-drivers/usb_cam/blob/772b25f4e2e8f94f54501a32d36c3bffca56141d/README.md
- **维护方短描述：** A ROS Driver for V4L2 USB Cameras
- **文档段落：** Supported ROS 2 Distros and Platforms、Quickstart、Building from Source、Running、Launching Multiple usb_cam's
- **核对结论：** 该仓库（v0.8.1，根目录 `LICENSE` 为 3-Clause BSD 条款，`package.xml` 标注 BSD，GitHub 识别为 `NOASSERTION`）是面向 Linux V4L2 USB 摄像头的 ROS 2 官方驱动包，基于 C++17 与 `ament_cmake_auto` 构建。工程解耦为无 `rclcpp` 依赖的底层采集/格式转换共享库 `usb_cam`（链接 OpenCV 与 FFmpeg `libavcodec`/`libavutil`/`swscale` 支持 YUYV/UYVY/MJPEG/RGB/MONO 等格式）以及注册为 `rclcpp_components` 可组合节点的 `usb_cam::UsbCamNode`（可执行程序 `usb_cam_node_exe`），支持 `image_raw`、`image_raw/compressed`、`camera_info` 发布、动态参数回调及 `set_capture` 服务控制，并附带多相机启动脚本 `launch/camera.launch.py`。
- [README.md](https://github.com/ros-drivers/usb_cam/blob/772b25f4e2e8f94f54501a32d36c3bffca56141d/README.md)
- [CMakeLists.txt](https://github.com/ros-drivers/usb_cam/blob/772b25f4e2e8f94f54501a32d36c3bffca56141d/CMakeLists.txt)
- [src/usb_cam_node.cpp](https://github.com/ros-drivers/usb_cam/blob/772b25f4e2e8f94f54501a32d36c3bffca56141d/src/usb_cam_node.cpp)
- [launch/camera.launch.py](https://github.com/ros-drivers/usb_cam/blob/772b25f4e2e8f94f54501a32d36c3bffca56141d/launch/camera.launch.py)

# zm0612/eskf-gps-imu-fusion：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/zm0612/eskf-gps-imu-fusion
- **入库日期：** 2026-12-10
- **核对范围：** readme.md 全文、CMake 构建、默认 YAML、主程序、融合调度、预测/校正核心与轨迹显示。
- **通读：** 已完成
- **核对的提交：** `4b57efe96dbf540fe4b485ee54309ee35fb91d29`
- **README：** https://github.com/zm0612/eskf-gps-imu-fusion/blob/4b57efe96dbf540fe4b485ee54309ee35fb91d29/readme.md
- **维护方短描述：** 误差状态卡尔曼ESKF滤波器融合GPS和IMU，实现更高精度的定位
- **核对结论：** 仓库是从记录文件读取数据的 C++ 示例，不是 ROS 在线节点。主程序接收 YAML 和数据目录；运行循环以 50 ms 以内的首对观测初始化，根据队首时间推进 IMU 预测，并在处理 GPS 时按配置执行位置校正。误差状态包含位置、速度、姿态及两类 IMU 偏置。源码的起始速度取自记录中的 true_velocity，因此不能把样例当作完全不依赖参考数据的自主初始化。输出 TUM 格式的融合、GPS 和参考轨迹供离线比较；未运行数据回放。
- [CMakeLists.txt](https://github.com/zm0612/eskf-gps-imu-fusion/blob/4b57efe96dbf540fe4b485ee54309ee35fb91d29/CMakeLists.txt)
- [config/config.yaml](https://github.com/zm0612/eskf-gps-imu-fusion/blob/4b57efe96dbf540fe4b485ee54309ee35fb91d29/config/config.yaml)
- [app/gps_imu_fusion.cpp](https://github.com/zm0612/eskf-gps-imu-fusion/blob/4b57efe96dbf540fe4b485ee54309ee35fb91d29/app/gps_imu_fusion.cpp)
- [src/eskf_flow.cpp](https://github.com/zm0612/eskf-gps-imu-fusion/blob/4b57efe96dbf540fe4b485ee54309ee35fb91d29/src/eskf_flow.cpp)
- [src/eskf.cpp](https://github.com/zm0612/eskf-gps-imu-fusion/blob/4b57efe96dbf540fe4b485ee54309ee35fb91d29/src/eskf.cpp)
- [data/display_path.py](https://github.com/zm0612/eskf-gps-imu-fusion/blob/4b57efe96dbf540fe4b485ee54309ee35fb91d29/data/display_path.py)

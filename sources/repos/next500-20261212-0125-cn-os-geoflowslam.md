# GeoFlowSlam：固定原文核对

- **类型：** 官方仓库
- **固定一手入口：** <https://github.com/HorizonRobotics/GeoFlowSlam/blob/40c89ab003700fcaf5847069142c8754da05bbd5/README.md> · <https://github.com/HorizonRobotics/GeoFlowSlam/blob/40c89ab003700fcaf5847069142c8754da05bbd5/script/tools/parse_d435i.sh> · <https://github.com/HorizonRobotics/GeoFlowSlam/blob/40c89ab003700fcaf5847069142c8754da05bbd5/script/run_orbslam/RGBD-Inertial/script/run_rgbd_vi_g1.py>
- **核对范围：** 固定 README 的构建、回放和数据链接；ROS2 bag 解析启动脚本、G1 RGBD-Inertial 启动器及其关联表处理。
- **通读：** 已完成

发布 README 区分 RGBD/IMU/里程计回放和 ROS2 示例；G1 回放脚本为图像关联生成 associate.txt 后交给 RGB-D-Inertial 可执行文件。公开回放执行不代表用于控制，也不是同步误差实测。

本页核对仓库与公开数据入口，未下载数据集或执行轨迹评测，算法数值应另对照论文协议。

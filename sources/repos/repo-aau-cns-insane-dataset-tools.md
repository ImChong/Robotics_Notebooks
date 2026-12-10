# aau-cns/insane_dataset_tools：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/aau-cns/insane_dataset_tools
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`data_extraction/extract_data.m`、`post_scripts/csv2bag.py`、`post_scripts/export_nav_img.py`、`post_scripts/export_stereo_img.py`、`post_scripts/export_tag_data.py`、`docker/dockerfile`、`conda_environment/env_insane.yml`（提交 `9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d`）。
- **通读：** 已完成
- **核对的提交：** `9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d`
- **README：** https://github.com/aau-cns/insane_dataset_tools/blob/9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d/README.md
- **维护方短描述：** Tools to process data from the INSANE data set
- **文档段落：** 入门指引、ROS 依赖构建、CSV 转 ROS bag、数据后处理与标定流程、许可声明
- **核对结论：** 该仓库为 INSANE 跨领域多传感器无人机数据集（18 路传感器、室内动捕/室外 RTK/火星模拟场景）的离线标定、真值生成与格式转换工具集，主线脚本以 MATLAB（依赖 `matlab_rosbag-0.5.0-linux64`）与 ROS Noetic Python 3 后处理脚本为主，并附带 `catkin_ws/src/insane_msgs` 自定义消息包（`MotorSpeed.msg`、`TagDistance.msg`）与 Docker/Conda 环境定义。Python 工具提供图像/标签提取（`export_nav_img.py`、`export_stereo_img.py`、`export_tag_data.py`）和 CSV 打包 ROS bag（`csv2bag.py`）入口，MATLAB 脚本承担磁力计标定、ROS bag 传感器提取与段间真值对齐。许可为 `BSD-2-Clause` 叠加非商业限制（`LICENSE` 明确禁止销售，学术使用须引用对应论文）。
- [README.md](https://github.com/aau-cns/insane_dataset_tools/blob/9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d/README.md)
- [data_extraction/extract_data.m](https://github.com/aau-cns/insane_dataset_tools/blob/9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d/data_extraction/extract_data.m)
- [post_scripts/csv2bag.py](https://github.com/aau-cns/insane_dataset_tools/blob/9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d/post_scripts/csv2bag.py)
- [post_scripts/export_tag_data.py](https://github.com/aau-cns/insane_dataset_tools/blob/9a1c8c0fdd195f2d869fff292f2ce5b273c5a03d/post_scripts/export_tag_data.py)

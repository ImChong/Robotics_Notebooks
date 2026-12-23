# Stereo_VO / twin_vo — 官方源码与运行文档

- **原文：** [项目仓库](https://github.com/Tim-HW/Stereo_VO) · [固定提交 e5363042](https://github.com/Tim-HW/Stereo_VO/tree/e5363042edb3b7498fa57ffb9d2caa90ebd26bef)（2026-12-22）
- **资料类型：** 开源仓库、技术文档与 C++ 教材
- **代码：** https://github.com/Tim-HW/Stereo_VO
- **项目页：** [Stereo VO 官方课程](https://tim-hw.github.io/Stereo_VO/) · [项目页归档](../sites/stereo-vo-twin-vo.md)
- **核对范围：** 根 README、课程导读与模块 0–10、`twin_vo` 的标定、跟踪、匹配、PnP、BA、ROS 2 与离线入口、KITTI 评测器、实验结果和 Checks 工作流、Docker 配置与许可。
- **通读：** 已完成
- **核查日期：** 2026-12-23
- **对应节点：** [Stereo_VO](../../wiki/entities/stereo-vo-twin-vo.md)

## 官方入口

| 入口 | 实际模块与条件 |
|---|---|
| `ros2 launch twin_vo kitti_stereo_vo.launch.py` | 启动 `kitti_reader` 和 `stereo_vo_node`，传入序列的 `calib.txt`。需要 ROS 2 Jazzy 与 KITTI 灰度双目数据。 |
| `kitti_runner --sequence … --calib … --output …` | 逐帧读 `image_0`、`image_1`，复用 `StereoOdometry::process`。可通过 `ros2 run` 查找可执行文件，运行无需 ROS 图。序列目录存在 `calib.txt` 时覆盖 YAML 内参与基线。 |
| `twin_vo/python/evaluate_kitti.py --gt … --est …` | 对已写出的轨迹计算刚体对齐 ATE、相对位姿误差和 KITTI 分段漂移。 |
| `ros2 run twin_vo_labs lab00_poses` 等 | C++ 实验，填写 `exercise.cpp` 后编译。第 10 号实验依赖 `glass-core`。 |

构建使用 C++17、OpenCV 和 GTSAM 4.3，官方 Docker 镜像基于 ROS 2 Jazzy。Linux 上 `./run.sh` 构建后播放 KITTI，完整下载约 22–23 GB。显示窗口依赖宿主图形环境，无头 ROS 回放可设 `display:=false`，离线默认不打开窗口。代码和课程原文采用 MIT，KITTI 衍生素材和地图数据分别遵循 KITTI 许可和 OpenStreetMap ODbL。

## 实验与测试的证据

- [README 与课程测量值](https://github.com/Tim-HW/Stereo_VO/blob/e5363042edb3b7498fa57ffb9d2caa90ebd26bef/course/tools/results.json)区分全序列 KITTI 00 与课程前 1200 帧实验。全序列 BA 对照还改变 PnP 的 RANSAC 阈值。KITTI 01 的旋转重投影修复与逐序列读取标定均见[原始提交](https://github.com/Tim-HW/Stereo_VO/commit/e5363042edb3b7498fa57ffb9d2caa90ebd26bef)。
- 固定提交的[上游 Checks](https://github.com/Tim-HW/Stereo_VO/actions/runs/51039219202)通过。工作流检查课程链接与引用数值，构建 `twin_vo` 和参考解版实验，也验证发给学生的练习能编译。它在 KITTI 00 的 0–1199 帧等实验输入上执行参考解，根据 `results.json` 复核实验记录，容差取 1% 和末位舍入容差中的较大值。实验 9 使用标定样例及真值位姿做坐标转换检查，工作流没有运行真实相机、ROS 双目回放或整段 KITTI 00/01 基准。
- 本次归档独立运行了 `python3 course/tools/check_course.py`，返回 `course OK`。全序列精度、吞吐、KITTI 01 修复前后的运行表现和协方差校准均引用项目方记录。本次未执行 C++ 实验或独立重跑 KITTI。

# Stereo VO with twin_vo — 官方项目页与课程

- **原文：** [公开课程主页](https://tim-hw.github.io/Stereo_VO/) · [固定提交 e5363042 的课程目录](https://github.com/Tim-HW/Stereo_VO/tree/e5363042edb3b7498fa57ffb9d2caa90ebd26bef/course)
- **资料类型：** 官方项目页、在线课程
- **代码：** https://github.com/Tim-HW/Stereo_VO
- **数据：** [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) 由 KITTI 官方提供，课程通过仓库脚本下载所需片段。仓库不分发完整数据集。
- **核对范围：** 公开主页的源码、实验和许可入口。主页 HTML 与固定提交的 `course/index.html` 一致，课程章节及实验入口以该提交为准。
- **通读：** 已完成
- **核查日期：** 2026-12-23
- **源码归档：** [Stereo_VO / twin_vo](../repos/stereo-vo-twin-vo.md)
- **对应节点：** [Stereo_VO](../../wiki/entities/stereo-vo-twin-vo.md)

## 原文要点

- 课程面向有基础线性代数与 C++ 基础的机器人学生，共 11 个约 30 分钟的模块。每节由预测或回顾题、概念与交互示意、C++ 实验和课末小测组成。
- 实验使用真实的 `twin_vo` 代码与 KITTI 样本。标准课程下载为 KITTI 00 的 0–1199 帧，约 600 MB。第 10 号实验还需要递归检出的 `glass-core` 子模块。
- 项目页链接到公开源码。课程原文与代码采用 MIT，KITTI 衍生素材及实验 9 标定文件遵循 KITTI 的 CC BY-NC-SA 3.0。

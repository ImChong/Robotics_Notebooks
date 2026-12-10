# SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓库主页与 `ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08` 提交下的 `README.md`、`CMakeLists.txt`、`build.sh`、`Dependencies.md`、`Changelog.md`、`Examples/RGB-D/rgbd_tum.cc`、`include/Detector.h`、`src/System.cc`、`evaluation/associate.py` 与 `evaluation/evaluate_ate_scale.py`。
- **通读：** 已完成
- **核对的提交：** `ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08`
- **README：** https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment/blob/ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08/README.md
- **维护方短描述：** This project is the result of my undergraduate dissertation. The localization in dynamic environment is to deploy TensorRT optimized YOLOX
- **文档段落：** Introdution、Acknowledgements、Prerequisites
- **核对结论：** 该仓库（GPL-3.0 许可）是在 ORB-SLAM3 基础上融入 Crowd-SLAM 与语义点云建图思路的动态环境 RGB-D SLAM 毕业设计实现。工程通过 `build.sh` 构建 `DBoW2`、`g2o`、`Sophus` 与共享库 `libORB_SLAM3.so`（依赖 OpenCV 4.4+、CUDA、TensorRT `NvInfer.h`、PCL 1.10、Pangolin 与 Eigen3），并以 `Examples/RGB-D/rgbd_tum` 为 TUM RGB-D 序列运行入口。系统在前端引入 `ORB_SLAM3::Detector` 检测动态行人边界框并剔除动态特征点，同时将语义信息传入 `pointcloudmapping` 与 `gco-v3.0` 图割/分割模块对三维点云着色；作者在 README 中坦承定位端仅处理行人目标，且语义分割精度不足会导致非目标点云误着色。
- [README.md](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment/blob/ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08/README.md)
- [CMakeLists.txt](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment/blob/ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08/CMakeLists.txt)
- [Examples/RGB-D/rgbd_tum.cc](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment/blob/ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08/Examples/RGB-D/rgbd_tum.cc)
- [include/Detector.h](https://github.com/SlamMate/CDS-SLAM-Semantic-mapping-in-dynamic-environment/blob/ba1f7280eddd56d1f2a88b0fc80cfdfc83d09e08/include/Detector.h)

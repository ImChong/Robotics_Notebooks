# NirAharon/BoT-SORT：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/NirAharon/BoT-SORT
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`requirements.txt`、`setup.py`、`tools/track.py`、`tracker/bot_sort.py`、`VideoCameraCorrection/VideoCameraCorrection/main.cpp`、`fast_reid/demo/demo.py`（提交 `251985436d6712aaf682aaaf5f71edb4987224bd`）。
- **通读：** 已完成
- **核对的提交：** `251985436d6712aaf682aaaf5f71edb4987224bd`
- **README：** https://github.com/NirAharon/BoT-SORT/blob/251985436d6712aaf682aaaf5f71edb4987224bd/README.md
- **维护方短描述：** BoT-SORT: Robust Associations Multi-Pedestrian Tracking
- **文档段落：** 性能指标、Anaconda 安装、MOT17/MOT20 数据与 ReID 块生成、YOLOX/YOLOv7 跟踪与视频 Demo
- **核对结论：** 该仓库为论文《BoT-SORT: Robust Associations Multi-Pedestrian Tracking》的官方 MIT 协议实现，基于 ByteTrack（YOLOX）与 FastReID 扩展而来，通过改进卡尔曼滤波状态向量（直接估计边界框中心、宽与高 `[x, y, w, h]`）、全局相机运动补偿（GMC：`tracker.gmc.GMC` 与 C++ `VideoCameraCorrection` 预计算变换矩阵）以及融合 IoU 与外观 ReID 余弦距离的双阶段数据关联（`BoTSORT.update`）提升多目标跟踪鲁棒性。工程入口包括 `tools/track.py`、`tools/track_yolov7.py`、`tools/demo.py`、`tools/interpolation.py` 与 `fast_reid/tools/train_net.py`，`setup.py` 打包安装 `yolox`（含 C++ 扩展 `yolox._C`）。
- [README.md](https://github.com/NirAharon/BoT-SORT/blob/251985436d6712aaf682aaaf5f71edb4987224bd/README.md)
- [tools/track.py](https://github.com/NirAharon/BoT-SORT/blob/251985436d6712aaf682aaaf5f71edb4987224bd/tools/track.py)
- [tracker/bot_sort.py](https://github.com/NirAharon/BoT-SORT/blob/251985436d6712aaf682aaaf5f71edb4987224bd/tracker/bot_sort.py)
- [VideoCameraCorrection/VideoCameraCorrection/main.cpp](https://github.com/NirAharon/BoT-SORT/blob/251985436d6712aaf682aaaf5f71edb4987224bd/VideoCameraCorrection/VideoCameraCorrection/main.cpp)

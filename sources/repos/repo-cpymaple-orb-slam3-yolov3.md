# cpymaple/ORB-SLAM3-YOLOv3：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/cpymaple/ORB-SLAM3-YOLOv3
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `2da0aac1874eee9e64abf955042d1296abca7594` 下的 `README.md`、`LICENSE`、`CMakeLists.txt`、`Dependencies.md`、`include/yolo.h`、`src/yolo.cc`、`Examples/Monocular/mono_kitti_yolo.cc` 与 `Examples/RGB-D/rgbd_tum_yolo.cc`。
- **通读：** 已完成
- **核对的提交：** `2da0aac1874eee9e64abf955042d1296abca7594`
- **README：** https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/README.md
- **文档段落：** 评测说明
- **核对结论：** 该仓库基于 ORB-SLAM3 v0.4 Beta（GPLv3 协议）衍生扩展，通过新增 `yolov3::yolov3Segment` 模块（`include/yolo.h`、`src/yolo.cc`）在视觉 SLAM 前端引入动态目标掩码剔除能力。源码中 `yolov3Segment` 调用 OpenCV DNN（`readNetFromDarknet` 与 CPU 推理后端）加载 `src/yolo/yolov3.cfg`、`src/yolo/yolov3.weights` 与 `src/yolo/coco.names`，对检测框区域执行椭圆核膨胀后生成反向二值掩码，供新增可执行目标 `mono_kitti_yolo`（`TrackMonocularyolo`）与 `rgbd_tum_yolo`（`TrackRGBDyolo`）使用。仓库 `README.md` 仍保留原版 ORB-SLAM3 内容，未单独补充 YOLOv3 权重的安装说明与评测表格。

## 已核对的关键文件

- [CMakeLists.txt](https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/CMakeLists.txt)
- [include/yolo.h](https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/include/yolo.h)
- [src/yolo.cc](https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/src/yolo.cc)
- [Examples/RGB-D/rgbd_tum_yolo.cc](https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/Examples/RGB-D/rgbd_tum_yolo.cc)
- [Examples/Monocular/mono_kitti_yolo.cc](https://github.com/cpymaple/ORB-SLAM3-YOLOv3/blob/2da0aac1874eee9e64abf955042d1296abca7594/Examples/Monocular/mono_kitti_yolo.cc)

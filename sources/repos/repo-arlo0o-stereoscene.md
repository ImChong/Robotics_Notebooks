# Arlo0o/StereoScene：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Arlo0o/StereoScene
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`LICENSE`、`run.sh`、`tools/train.py`、`tools/fp16/train.py`、`tools/create_data.py`、`tools/data_converter/kitti_converter.py`、`projects/configs/occupancy/semantickitti/stereoscene.py` 与 `projects/mmdet3d_plugin/occupancy/detectors/bevocc_kitti.py`。
- **通读：** 已完成
- **核对的提交：** `3ffdd3f3e0b99cbb0ff3f5208113521c011053b1`
- **README：** https://github.com/Arlo0o/StereoScene/blob/3ffdd3f3e0b99cbb0ff3f5208113521c011053b1/README.md
- **维护方短描述：** \[IJCAI 2024\]Official PyTorch Implementation of Bridging Stereo Geometry and BEV Representation with Reliable Mutual Interaction for Semantic…
- **核对结论：** 该仓库为 IJCAI 2024 论文《StereoScene》（BRGScene 框架）的官方 PyTorch / MMDetection3D 实现，面向 SemanticKITTI 3D 语义场景补全任务。其训练链路通过 `tools/train.py`（单卡）或 `run.sh` 调用 `tools/dist_train.sh`（多卡），基于 `projects/configs/occupancy/semantickitti/stereoscene.py` 加载双目图像与稀疏 LiDAR 监督（`process_kitti.sh` 预处理），构建 EfficientNet-B7 主干、SECONDFPN、体素视角变换与 3D 占据解码头进行训练与评估。仓库以 Apache-2.0 协议发布，依赖 Python 3.7、PyTorch 1.10.1、mmcv-full 1.4.0 及 mmdetection3d v0.17.1 等特定历史版本；本次仅做静态核对，未执行训练或推理测试。
- [projects/configs/occupancy/semantickitti/stereoscene.py](https://github.com/Arlo0o/StereoScene/blob/3ffdd3f3e0b99cbb0ff3f5208113521c011053b1/projects/configs/occupancy/semantickitti/stereoscene.py)
- [tools/train.py](https://github.com/Arlo0o/StereoScene/blob/3ffdd3f3e0b99cbb0ff3f5208113521c011053b1/tools/train.py)
- [run.sh](https://github.com/Arlo0o/StereoScene/blob/3ffdd3f3e0b99cbb0ff3f5208113521c011053b1/run.sh)
- [projects/mmdet3d_plugin/occupancy/detectors/bevocc_kitti.py](https://github.com/Arlo0o/StereoScene/blob/3ffdd3f3e0b99cbb0ff3f5208113521c011053b1/projects/mmdet3d_plugin/occupancy/detectors/bevocc_kitti.py)

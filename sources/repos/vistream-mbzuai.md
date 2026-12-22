# RCL-Robotics/VIStream

- **代码：** https://github.com/RCL-Robotics/VIStream
- **核查版本：** [26b1150](https://github.com/RCL-Robotics/VIStream/tree/26b1150b5b547c9a38c8c95e03636cb04a19cc19)，2026-12-22 查验
- **许可：** GPL-3.0，第三方依赖见仓库 `THIRD_PARTY_NOTICES.md`
- **论文：** [arXiv:2612.04142v1 归档](../papers/vistream-mbzuai.md)
- **项目页：** [官方站归档](../sites/vistream-mbzuai.md)

## 开放范围

| 资源 | 实际发布 |
|---|---|
| 实现 | 公开 `ov_msckf` 估计器、`ov_init` 初始化、`ov_core` 共用模块、`ff3d_ros` 推理桥、ROS 1 Noetic 构建与 Docker 入口、基准配置、评测和可视化脚本。核查时 GitHub Releases 无附件。 |
| 数据 | 仓库带转换脚本和少量参考轨迹（如 KITTI-360 的 0003、0007），完整传感数据需从 [Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/)、[KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) 或 [UMA-VI](https://zenodo.org/records/7809282) 获取。未在 VIStream 的官网或代码入口找到 §7.4 的十段自采初始化录制下载。 |
| 模型与权重 | VIStream 提供推理适配器，骨干 [HorizonStream 源码](https://github.com/3DAgentWorld/HorizonStream) 与 [HorizonStream.pt](https://huggingface.co/NicolasCC/HorizonStream) 从上游单独获取。仓库未发布 VIStream 自有权重；离线外观检索另需 SALAD 模型。 |

## 源码入口

- `vistream.sh DATASET BAG` 交给 `ov_eval/scripts/vistream_oneclick.py`。以 Oxford Spires 为例，`ov_eval/scripts/run_oxford_stream.sh` 拉起 ROS master、`ff3d_ros/ros/inference_node.py` 和 `ov_msckf/vistream_estimator`，由估计器读取包并按设定速率回放。
- `ov_init/src/init/InertialInitializer.cpp` 加上 `ov_msckf/src/core/VioManagerHelper.cpp` 分别调用 `FF3DInitializer` 并把通过校验的初始状态交给滑窗；`VioManager.cpp` 调度流式请求、接受仍与活跃帧对应的结果，推理节点通过 HorizonStream 适配器发布点、位姿和深度。协议及话题见 `ff3d_ros/README.md`。
- `scripts/oxford/export_map.py` 与 `scripts/oxford/evaluate_map.py` 是论文地图导出与扫描评分入口。默认展示另走离线精修；要看在线结果可指定 `--no-offline`。

## 对 wiki 的映射

- [VIStream（MBZUAI）论文实体](../../wiki/entities/paper-vistream-mbzuai.md)

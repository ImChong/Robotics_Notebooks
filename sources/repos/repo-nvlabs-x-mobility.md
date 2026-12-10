# NVlabs/X-MOBILITY：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/NVlabs/X-MOBILITY
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`LICENSE`、`Dockerfile`、`requirements.txt`、`setup.py`、`train.py`、`evaluate.py`、`model/trainer.py`、`model/x_mobility/x_mobility.py` 以及 ROS 2 部署包 `ros2_deployment/x_mobility_navigator/setup.py` 与 `x_mobility_navigator.py`。
- **通读：** 已完成
- **核对的提交：** `5837aead8902a2f4afdeb372548c45a6b0f8d69b`
- **README：** https://github.com/NVlabs/X-MOBILITY/blob/5837aead8902a2f4afdeb372548c45a6b0f8d69b/README.md
- **维护方短描述：** X-MOBILITY
- **文档段落：** 入门指引、引用信息
- **核对结论：** 该仓库为 NVIDIA 研究论文《X-Mobility: E2E Generalizable Navigation with World Modeling》（arXiv:2410.17491）的官方 PyTorch Lightning 训练、评估与 TensorRT/ROS 2 部署实现。模型主体 `XMobility` 通过 `gin-config` 装配 `ObservationEncoder`、循环状态空间世界模型（`RSSM`）、解耦动作策略头（`ActionPolicy`）及语义/RGB/深度解码与扩散重建头，支持在 Hugging Face 发布的 Isaac Sim 与 LeRobot 数据集上进行世界模型预训练或联合策略训练（`train.py` / `evaluate.py`）。部署链路通过 `onnx_conversion.py` 与 `trt_conversion.py` 导出 TensorRT 引擎，并由 ROS 2 节点 `XMobilityNavigator` 以 5 Hz 定时器消费 `/front_stereo_camera/left/image_raw`、`/chassis/odom` 与 `/route` 或 `/goal_pose` 输出 `/cmd_vel` 与 `/x_mobility_path`。仓库采用 Apache-2.0 协议；本次仅完成静态代码核对，未运行 Docker 容器、训练评估或 TensorRT 实机导航。
- [train.py](https://github.com/NVlabs/X-MOBILITY/blob/5837aead8902a2f4afdeb372548c45a6b0f8d69b/train.py)
- [model/x_mobility/x_mobility.py](https://github.com/NVlabs/X-MOBILITY/blob/5837aead8902a2f4afdeb372548c45a6b0f8d69b/model/x_mobility/x_mobility.py)
- [model/trainer.py](https://github.com/NVlabs/X-MOBILITY/blob/5837aead8902a2f4afdeb372548c45a6b0f8d69b/model/trainer.py)
- [ros2_deployment/x_mobility_navigator/x_mobility_navigator/x_mobility_navigator.py](https://github.com/NVlabs/X-MOBILITY/blob/5837aead8902a2f4afdeb372548c45a6b0f8d69b/ros2_deployment/x_mobility_navigator/x_mobility_navigator/x_mobility_navigator.py)

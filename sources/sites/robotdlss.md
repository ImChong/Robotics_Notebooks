# RobotDLSS 官方项目页与发布资源

- **项目：** [RobotDLSS](https://allenai.github.io/RobotDLSS/)。
- **论文：** [arXiv:2612.14021v2](https://arxiv.org/abs/2612.14021v2)。
- **代码：** [allenai/RobotDLSS](https://github.com/allenai/RobotDLSS)；推理与重渲染工具公开可读，仓库许可尚未正式确定（研究/评估仅邀请协作者、不得再分发）。
- **模型：** [allenai/RobotDLSS 固定 revision](https://huggingface.co/allenai/RobotDLSS/tree/fe526163c578aa0d7039bc9ae6f6010b917149bd)；公开非 gated，full 权重4.85 GB，蒸馏 L/M/S 分别2.35/1.72/1.30 GB，模型仓约10.63 GB（含示例和其他资源）；full另需上游 FLUX.2-klein-4B。DINOv3 派生权重遵循 DINOv3 License，FLUX 部件 Apache-2.0。模型卡说明研究教育用途。
- **数据：** [RobotDLSS-MolmoSpaces 固定 revision](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces/tree/b1ded9d239ef1c28fbf3a35e155caa99d0412881)，非 gated、ODC-BY 1.0，底层场景资产各自许可（含非商用），849文件约1.267 TB。
- **核对日期：** 2026-12-29。
- **核对范围：** 项目主页全部技术、应用、蒸馏及局限段落；官方文档 quickstart、distilled、data、Python API、CLI 等主要使用入口；HF 固定模型与数据 README 及 API 资源规模。数据集、模型权重和示例视频未整体下载。
- **通读：** 已完成

## 发布与实用条件

- 论文 full 模型用于训练数据，后续蒸馏版更适合闭环观察；单张 L40S、512×512、单相机逐帧、GPU内输入输出、预热后 44/69/131 FPS，H100 62/89/160 FPS。单相机逐帧 full 同条件 L40S 3.2 FPS/H100 6.9 FPS；不可混为论文 H100 14.5 FPS、448×256 的吞吐。
- 蒸馏版单相机串行，不做 full 的跨相机联合注意力；每帧需深度与位姿。L/M/S 前帧上下文更新频率不同，S 不读前帧（仍读锚帧与长期记忆），细节及一致性下降；TensorRT/FP8 加速依设备能力。
- 数据卡：521,555 episodes（516,131 train、5,424 val），91,756 houses，每段两套独立外观，两路 RGB。仅两路视频，其余传感器虽被轨迹文件引用却未包含。624×352编码，实际448×256，15fps封装每隔帧重复，实际7.5fps；先按有效轨迹索引过滤 replay check 失败段。原 h5 状态/动作不变。
- 主页明确 RobotDLSS 与 NVIDIA 无关联，DLSS 是 NVIDIA 商标。

[论文归档](../papers/robotdlss-arxiv-2612-14021.md) · [源码归档](../repos/robotdlss.md)

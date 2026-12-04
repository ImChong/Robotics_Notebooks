# Xiaomi-Robotics-U1 官方代码、模型与复现边界

- **仓库：** [固定提交 47cac37](https://github.com/XiaomiRobotics/Xiaomi-Robotics-U1/tree/47cac37fb9df1d219e2dfaa6d4445a429737bd32)，Apache-2.0
- **项目页：** [官方发布核验](../sites/xiaomi-robotics-u1.md)
- **论文：** [arXiv v2 归档](../papers/xiaomi_robotics_u1_arxiv_2612_01730.md)
- **核对日期：** 2026-12-04

| 组件 | 官方快照 | 文件核验 |
| --- | --- | --- |
| 标准 AR | [Xiaomi-Robotics-U1](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-U1/tree/7b017e379d7db068261253d96641edadf58e7d36) | 15 个 safetensors 分片 |
| ScanAR | [Xiaomi-Robotics-U1-ScanAR](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-U1-ScanAR/tree/3af0dfb7536868acb1a129c86a1651fe1b2e377f) | 14 个 safetensors 分片 |
| IBQ 视觉分词器 | [BAAI/Emu3.5-VisionTokenizer](https://huggingface.co/BAAI/Emu3.5-VisionTokenizer/tree/a5c45bdb8084763048e094ae124778bfeca7d5ee) | 1 个 safetensors 文件 |

三份模型元数据均标 Apache-2.0、无需申请访问；只核对元数据与文件列表，未下载大权重。仓库含 Transformers 推理、vLLM 0.11.0 后端与补丁、Web 服务，以及 FSDP2 的 AR/ScanAR 监督训练和可选蒸馏。公开训练指引用通用 T2I/X2I 数据和预分词索引格式演示，不等于已提供论文全部机器人数据与奖励流水线。

**入口与实测：** `xr-u1-generate` 进入 `src/xr_u1/cli.py`；CPU 跑通上游 11 项 prompt 测试，并验证 CLI 帮助、官方三图 `scene_edit` 以及默认双臂状态的 `scene_gen` 任务构造。没有加载 34B、运行训练或复跑机器人基准。

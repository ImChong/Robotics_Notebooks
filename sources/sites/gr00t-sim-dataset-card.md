# NVIDIA GR00T 跨本体模拟数据集与合成数据流程
- **来源：** <https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim>
- **对应官方博客：** <https://developer.nvidia.com/blog/accelerate-generalist-humanoid-robot-development-with-nvidia-isaac-gr00t-n1/>（2025-03-18），<https://developer.nvidia.com/blog/enhance-robot-learning-with-synthetic-trajectory-data-generated-by-world-foundation-models/>（2025-06-16）
- **通读：** 已完成
- **核对范围：** 完整数据卡 README、许可字段、HF 文件总量视图；两篇 NVIDIA 技术博客正文。未下载 1.91 TB 全量数据或独立验证轨迹。
- **公开数据范围：** CC BY 4.0；9k 跨本体双臂、240k GR-1 桌面、24k GR-1 桌面下采样、72k 单臂 RoboCasa、102 条 G1 DC 行走/苹果放盘轨迹。下采样可能与原集重叠，不能加总为唯一轨迹；页面 527,962 行不是唯一机器人 episode 数。数据卡是后训练子集，不代表全部 8375.7h 预训练数据。
- **合成流程辨析：** 初版论文 §3 使用基于 DexMimicGen 的物理轨迹扩展，以及 WAN2.1 图生视频分类/重标注、LAPA 或 IDM 伪动作。官方后续 GR00T-Mimic blueprint 用 Omniverse 和 Cosmos Transfer-1 扩展已有技能示范；GR00T-Dreams blueprint 用 Cosmos Predict-2 和 Cosmos Reason、IDM 扩展行为与场景，再训练 VLA。N1.5 的 36h 指合成数据生成相关过程，不是 VLA 全量训练。
- **导读：** [N1](../../wiki/entities/paper-hrl-stack-34-gr00t-n1.md)，[GR00T-Dreams](../../wiki/entities/paper-gr00t-dreams-synthetic-trajectories.md)。

- Mimic 蓝图本身的一手文档与固定源码：[官方技术博客](../blogs/nvidia-gr00t-mimic-blueprint.md)、[代码归档](../repos/nvidia-gr00t-mimic-blueprint.md)。

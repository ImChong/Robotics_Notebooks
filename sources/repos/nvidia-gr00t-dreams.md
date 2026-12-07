# NVIDIA/GR00T-Dreams：官方共享实现核对

- **仓库：** [NVIDIA/GR00T-Dreams](https://github.com/NVIDIA/GR00T-Dreams) · [固定提交 ec3881d](https://github.com/NVIDIA/GR00T-Dreams/tree/ec3881d44545016871997f8e17dd15f1d792e91d)
- **代码许可：** 根目录 Apache-2.0；外部模型权重和数据各自适用发布方条款。
- **核对范围：** README 全部五步、Reference Architecture、GR-1 preprocess/finetune shell 入口、convert_directory.py、split_video_instruction.py，以及视频预处理、LeRobot 打包及 IDM 动作写入的主数据链。
- **通读：** 已完成
- **原文：** [NVIDIA 蓝图技术文章与证据范围](../blogs/nvidia-gr00t-dreams-blueprint.md)；[DreamGen 论文](https://arxiv.org/abs/2505.12705)，不是蓝图的另一个名称。

公开入口包含 DreamGen 风格的生成、预处理、IDM 伪动作、GR00T N1 微调及 DreamGenBench 评测；Cosmos Predict-2 适配和生成依赖外部仓。蓝图文章的 Cosmos Reason 质量闸与该仓公开的 Qwen/GPT-4o 指令跟随、物理对齐评测不是同一配置。未从发布入口验证 N1.5 内部生产流程可一键复现。

用一个本地生成的 16 帧 MP4 实际运行 convert_directory.py 与 split_video_instruction.py 的独立 CLI，核验目录、标注文字与两次 MP4 输出逐字节相同。未下载模型权重或运行 GPU 推理、训练与真机。

# VAGA 官方代码、模型与评测归档

- **固定源码：** [78def3e](https://github.com/hu-zijing/VAGA/tree/78def3eedb8c48d6ba953467fc8ff28cc7de4629)，根目录 MIT。核对 README、`src/vaga_abd/cli.py`、`inputs.py`、`inference.py` 与 `postprocess.py`，第三方组件许可另查。
- **权重与数据：** [VAGA-ABD](https://huggingface.co/zj-hu/VAGA-ABD) 发布设置与 safetensors；[VAGA-Bench](https://huggingface.co/datasets/zj-hu/VAGA-Bench) 的项目 README 记录 150 段、407 个视角视频、712 条子任务。没有下载或运行权重。
- **公开边界：** 可检查边界分数、局部峰及动作事件输出、时间评测入口；视觉动作提取、事件聚合不在该提交发布范围。不能把推理 CLI 当成完整端到端标注和 VLA 训练栈。

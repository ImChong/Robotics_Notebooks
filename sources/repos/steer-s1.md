# Steer-S1 官方实现及发布

- **类型：** repo
- **代码：** https://github.com/hanyangyu1021/Steer-S1
- **固定版本：** [e7bda200d3446ea575f9ddee59a0490f0357c496](https://github.com/hanyangyu1021/Steer-S1/tree/e7bda200d3446ea575f9ddee59a0490f0357c496)
- **许可证：** [MIT](https://github.com/hanyangyu1021/Steer-S1/blob/e7bda200d3446ea575f9ddee59a0490f0357c496/LICENSE)
- **模型权重：** [Hugging Face 文件列表](https://huggingface.co/Hanyangyu/Steer-S1-ckpt/tree/8dce41c3205477e5cf0c76638e43c86790b179dc)，模型卡标注 MIT。
- **数据：** [ModelScope 仿真后训练引导数据](https://www.modelscope.ai/datasets/hanyangyu1021/Steer-S1-data)，范围按作者 README。
- **项目页：** https://hanyangyu1021.github.io/Steer-S1/
- **论文：** https://arxiv.org/abs/2612.15277v2

## 发布与时序核对

- HF 文件清单列出预训练、RoboTwin、RoboDojo 三个 safetensors、配套配置和 tokenizer；两个微调目录另有归一化统计。没有下载权重或运行基准。
- README 列仿真后训练数据：RoboTwin Clean 50 项 × 50 段，RoboDojo arx_x5 35 项 × 100 段。XTrainer2 井字棋 100 段标为 Coming soon，未核实全量 SteerData 发布。
- [RoboDojo 单环境桥接源码](https://github.com/hanyangyu1021/Steer-S1/blob/e7bda200d3446ea575f9ddee59a0490f0357c496/benchmarks/robodojo/gpt/visual_wam/online.py)：结束上一动作块并收集反馈，传给 `planner.predict`；首个请求带引导，随后按 `actions_remaining` 读取同一块；校验 EEF20 后变换到 link6，返回仿真端。

- [论文归档](../papers/steer-s1_arxiv_2612_15277_v2.md) · [项目页归档](../sites/steer-s1.md) · [详情](../../wiki/entities/paper-steer-s1.md)

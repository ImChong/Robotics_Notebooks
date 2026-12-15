# OSReward（OS-Copilot）

- **官方项目页：** https://os-copilot.github.io/OSReward-Home/
- **实现：** https://github.com/OS-Copilot/OSReward
- **静态核对版本：** [0e1e401910e4033c7d3dc2631dc7171dd3c99d9a](https://github.com/OS-Copilot/OSReward/tree/0e1e401910e4033c7d3dc2631dc7171dd3c99d9a)。
- **数据：** [OSReward](https://huggingface.co/datasets/OS-Copilot/OSReward) 与训练用 [OS-Shepherd-100K](https://huggingface.co/datasets/OS-Copilot/OS-Shepherd-100K) 分布发布。模型权重见官方项目页。
- **核对入口：** `eval_pipeline/README.md` 与 `eval_pipeline/run_judge.py`。包含 Full / Hard 二分类评测、Parquet 索引、按轨迹加载图像、模型标签解析与逐模型报告。未调用模型接口或重跑打分。
- **发布范围：** 参考二分类脚本接受 Full / Hard，两者使用同一格式；Multi 的序数质量标注与二分类入口的口径不同。

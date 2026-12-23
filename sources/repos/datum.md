# Datum-4B 官方仓库归档

- **原文：** [GitHub](https://github.com/bennidict23/Datum-4B)
- **代码：** https://github.com/bennidict23/Datum-4B
- **许可证：** Apache-2.0
- **版本：** [e54223a0f1c68b2d1924039c390d9fe511d30624](https://github.com/bennidict23/Datum-4B/commit/e54223a0f1c68b2d1924039c390d9fe511d30624)
- **核对范围：** README、datum/__main__.py、protocol.py、libero.py、qwen.py、data.py、sft.py、generation/jobs.py、generation/skills.py（verify/chain）、rl/recipe.py、rl/launch.py 及真实机器人样例。
- **通读：** 已完成
- **数据：** https://huggingface.co/datasets/benni23/Datum-LIBERO
- **权重：** https://huggingface.co/benni23/Datum-4B-SFT 及 https://huggingface.co/benni23/Datum-4B-RL
- **对应节点：** [Datum](../../wiki/entities/paper-datum.md)

公开 CLI：generate 生成示范；sft 训练 LoRA 后合并；RL 基于 PEAR 补丁训练；predict 只预测，libero 执行完整闭环；真实样例 replay 是离线目标转换预览，非机械臂运行。发布方说明公开 GPU pipeline 尚未完整重跑。公开 runner 单回合 Transformers 与论文 vLLM 并行不同，结果可能不同。本次未加载 GPU 权重或实际训练。
 
Hugging Face 两个模型卡及数据集卡均已阅读：权重已经合并；公开 Parquet 只含 68,705 独立决策，原池另 472 未采样；98,832 JSONL 训练记录包含重复和动作表达变化，通用回放未公开。模型卡明确 MMLU-Pro test split 有回放数据，不能作为留出评测。

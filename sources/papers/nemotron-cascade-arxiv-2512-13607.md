# Nemotron-Cascade：将级联强化学习扩展到通用推理模型

- **论文：** [arXiv:2512.13607v2](https://arxiv.org/abs/2512.13607v2)，2026-03-27；[PDF](https://arxiv.org/pdf/2512.13607v2) · [HTML](https://arxiv.org/html/2512.13607v2)。
- **机构：** NVIDIA；Boxin Wang、Chankyu Lee、Nayeon Lee 等，详见论文首页。
- **官方资产：** [NVIDIA 的模型、阶段检查点及训练数据合集](https://huggingface.co/collections/nvidia/nemotron-cascade)，详见[发布记录](../models/nemotron-cascade.md)。
- **会议：** NeurIPS 2026 主会最佳论文（悉尼），见[组委会公告](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/)。
- **核对范围：** v2 正文 §§1–8 及附录 A–E，重点复核分阶段评价、双模式训练比较、竞赛推理预算、评测口径与训练配置。
- **通读：** 已完成

## 摘录与映射

1. 图 2、§§3–4：从 Qwen3 8B/14B Base 出发，多阶段 SFT 后依次做对齐、指令跟随、数学、代码和软件工程 RL。同一模型逐阶段接续，而不是把多个推理器串起来。对 wiki 的映射：[强化学习](../../wiki/methods/reinforcement-learning.md)。
2. §§2–3：8B 双模式使用同一提示下的两种监督答案；RLHF 批次对两模式均衡。论文比较的是思考配置与相应检查点，不能与延迟或其他参数规模混用。对 wiki 的映射：[Nemotron-Cascade](../../wiki/entities/paper-nemotron-cascade.md)。
3. §§5–7、附录 B/D/E：表 1 的基准成绩、IOI 测试时扩展与历史 Codeforces Elo 是不同协议；不能用一个指标代替整体泛化。对 wiki 的映射：[AI 基准评估](../../wiki/methods/ai-benchmark-evaluation.md)。

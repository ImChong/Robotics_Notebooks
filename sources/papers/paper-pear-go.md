# PEAR-Go: Learning to Use Robots Efficiently

- **原文：** [作者发布](https://arxiv.org/abs/2612.29072v1) · [PDF](https://arxiv.org/pdf/2612.29072v1)。
- **核对范围：** arXiv v1。19 页，正文 §1–7、附录 A–D；核对图 1–8 说明及表 1–11。
- **通读：** 已完成
- **复现边界：** 依赖可用的切分、初始化及子任务验收。 token 降幅不是闭环延迟降幅，不能据此外推真机。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/czg1225/PEAR-Go/blob/2b632a87d446967cde7e0c048580b73ee248971c/pear/eval/embodied.py)（静态核对，未执行）

- **正文核对补记：** 附录 C.1 区分了示范和训练监督：1,955 条示范用于恢复 10,492 个经过验证的起始状态，加上 2,000 个基准起始状态共 12,492 个；示范动作不进入强化学习损失。表 2 的 78% 指每回合生成 token 减少，不是延迟。表 3 另测上下文丢弃：LIBERO 每轮上下文 18.5k→10.8k、成功率 76.5%→76.2%；RoboLab 72.1k→22.3k、26.8%→24.9%。附录 B.3 的时延估算只计解码，不含预填充和执行。

- **发布文件补核（2026-12-21）：** [模型卡](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO)、[权重树](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO/tree/076dae2) 与 [数据卡和 CPU 验收说明](https://huggingface.co/datasets/Zigeng/LIBERO-Atomic)。仅核对卡片、文件清单和使用说明；未下载分片或执行检查。详见节点的工程实践。

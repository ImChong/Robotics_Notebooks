# PEAR-Go: Learning to Use Robots Efficiently

- **原文：** [作者发布](https://arxiv.org/abs/2612.29072v1) · [PDF](https://arxiv.org/pdf/2612.29072v1)。
- **核对范围：** arXiv v1。19 页，正文 §1–7、附录 A–D；核对图 1–8 说明及表 1–11。
- **通读：** 已完成
- **复现边界：** 依赖可用的切分、初始化及子任务验收。 token 降幅不是闭环延迟降幅，不能据此外推真机。 未运行外部代码或模型。
- [固定版本的源码入口](https://github.com/czg1225/PEAR-Go/blob/2b632a87d446967cde7e0c048580b73ee248971c/pear/eval/embodied.py)（静态核对，未执行）

- **正文核对补记：** 附录 C.1 区分了示范和训练监督：1,955 条示范用于恢复 10,492 个经过验证的起始状态，加上 2,000 个基准起始状态共 12,492 个；示范动作不进入强化学习损失。表 2 的 78% 指每回合生成 token 减少，不是延迟。表 3 另测上下文丢弃：LIBERO 每轮上下文 18.5k→10.8k、成功率 76.5%→76.2%；RoboLab 72.1k→22.3k、26.8%→24.9%。附录 B.3 的时延估算只计解码，不含预填充和执行。

- **发布文件补核（2026-12-21）：** [模型卡](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO)、[权重树](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO/tree/076dae2) 与 [数据卡和 CPU 验收说明](https://huggingface.co/datasets/Zigeng/LIBERO-Atomic)。仅核对卡片、文件清单和使用说明；未下载分片或执行检查。详见节点的工程实践。

- **增量复核（2027-01-01）：** [论文](https://arxiv.org/abs/2612.29072) 仍为 v1；项目页可访问。代码 [178df3c](https://github.com/czg1225/PEAR-Go/commit/178df3c7c0f433865f6a12136575fc3cbd3ae566) 相比上次核对的 2b632a8 仅调整 README 的 BibTeX 排版，不涉及训练或评测实现。HF [模型 revision 076dae2](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO/tree/076dae260941b394c705c0f98d739ba616f09f93) 和 [数据 revision 6e199f8](https://huggingface.co/datasets/Zigeng/LIBERO-Atomic/tree/6e199f8a49b84998d7fd563974fa7ccedca158d8) 均为 2026-12-19 的公开版本。模型两个分片字节和为 55,635,071,320；数据 starts 一份 Parquet 7,510,279 B、frames 25 份 Parquet 5,031,422,871 B；[HF Dataset Viewer size API](https://datasets-server.huggingface.co/size?dataset=Zigeng%2FLIBERO-Atomic) 分别报告 12,492 行，两配置总计 24,984 行并非 24,984 个独立任务。模型与代码 Apache-2.0，数据 CC BY 4.0，数据配套代码 Apache-2.0。

- **公开表格独立静态审计：** 下载固定 revision 6e199f8 的 [starts Parquet](https://huggingface.co/datasets/Zigeng/LIBERO-Atomic/blob/6e199f8a49b84998d7fd563974fa7ccedca158d8/data/starts/train-00000-of-00001.parquet)，用 SHA-256 与 HF LFS OID 对照一致（2d6bd71f00cfbdfe3cb7cc7dd4b3896537cc1c51dfbcaae22a2e4f3d7e5ba0d2）。PyArrow 读得 12,492 条唯一 ID、25 个逻辑列；按 source 统计 demo/trial=10,492/2,000，demo 的 (source_file, source_demo) 去重 1,955，按 type 统计 grasp/place/unary=5,872/5,733/887，(suite, task_id) 去重 40。数据配套 LICENSE-CODE 文件读取为 Apache-2.0。仅验证数据结构、计数和文件完整性；未下载图像/模型分片，不代表可用的 MuJoCo 环境或性能复现。

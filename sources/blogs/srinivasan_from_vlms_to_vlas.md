# From VLMs to VLAs: Vision-Language-Action Models for Robot Control

- **作者原文：** [Anirudh Srinivasan，From VLMs to VLAs](https://srini-anirudh.github.io/blogs/from-vlms-to-vlas/)，VLM 指南第 15 篇。页面分别标注 2026-07-12（Published）、2026-11-06（First online）和 2026-11-07（Last modified）。
- **核对范围：** 2026-12-08 通读作者正文，从闭环控制、跨本体、动作表征与快慢系统，到数据、训练、视频、评测与安全；对读图 3、4、8 和示例边界。文中引用的历史结果归各原论文，不把教程当作新评测或最新模型榜单。
- **通读：** 已完成
- **代码：** [作者配套实验，固定版本 e47ac6e](https://github.com/srini-anirudh/blog-coding-tutorials/tree/e47ac6e1708faa57f665ef90cee7e1c413b3aebc/labs/from-vlms-to-vlas)，仓库代码 MIT；不自动延伸到博客内容、外部模型和数据集。该仓是多篇文章共享的教学仓，本页仅对应此 lab。
- **复核：** 用 CPU 调用 `vlalab.loop.simulate` 核对 50 Hz、H=10、固定 80 ms、默认单种子的 sync / async 暂停比例为 30% / 2%（含初始等待）；同时以 `wilson_interval` 算出独立二项试验 10/20 的 95% 区间约 29.9%–70.1%。未跑完整实验集、训练实际 VLA 或运行真机。
- **对应上游原文：** [FAST](https://arxiv.org/abs/2501.09747) · [Real-Time Chunking](https://arxiv.org/abs/2506.07339)。教学脚本的 blend 使用线性衔接，不是 RTC 的 inpainting。

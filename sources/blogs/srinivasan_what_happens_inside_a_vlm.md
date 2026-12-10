# What Happens Inside a VLM: Interpretability of Vision-Language Models

- **作者原文：** [Anirudh Srinivasan，What Happens Inside a VLM](https://srini-anirudh.github.io/blogs/what-happens-inside-a-vlm/)，VLM 指南第 18 篇。
- **日期口径：** 页面分别标注 2026-10-04（Published）、2026-11-06（First online）、2026-11-07（Last modified）。
- **核对范围：** 通读正文的表征、视觉信息流、盲测、连接器、幻觉、特征干预、限制与调试清单，并逐项区分示意图、引用论文与作者配套实验；另核对实验 README、两条入口、模型与干预代码、结果文件。
- **通读：** 已完成
- **配套代码：** [教学实验 e47ac6e](https://github.com/srini-anirudh/blog-coding-tutorials/tree/e47ac6e1708faa57f665ef90cee7e1c413b3aebc/labs/what-happens-inside-a-vlm)。这是同一教学仓内独立 lab，不是另一个模型发布。
- **原始研究索引：** [LLaVA 跨模态信息流](https://arxiv.org/abs/2411.18620v2)、[连接器信息损失](https://arxiv.org/abs/2509.11986)、[MMStar 无图基线](https://arxiv.org/abs/2403.20330)。仅在本文所需范围交叉核对对应主张，不等于此次重新通读所有引文。
- **复核边界：** 阅读作者提交的 JSON 与源码；未下载模型权重、重跑模型或复测机器人任务。实验采用 SmolVLM-256M-Instruct、小样本合成形状与候选答案首 token 强制选择。

| 作者实验 | 可核查结果 | 边界 |
| --- | --- | --- |
| 60 道颜色题 | 真图 86.7%，灰图 21.7%，去图 38.3%，基础语言模型 28.3% | 灰图与去图是不同干预；多模态增益按未四舍五入值为 48.3 个百分点 |
| 两圆是否重叠 | VLM 强制选答 47.5%，编码器探针 100% | 作者的合成样本与探针设置；不表示所有失败必在解码 |
| 补丁与剪枝 | 对最小改色对，补丁脚本只保留原答案概率差至少 0.5 的样本；作者的注意力剪枝比等量随机剪枝更差 | 样本筛选限制外推；不可用作 FastV 的普遍结论 |

## 对 wiki 的映射

- [VLM 内部发生了什么](../../wiki/entities/blog-srinivasan-what-happens-inside-a-vlm.md)
- [机制可解释性](../../wiki/concepts/mechanistic-interpretability.md)

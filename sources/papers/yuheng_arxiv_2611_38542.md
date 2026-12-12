# Yuheng: Toward Universal Progress Modeling through In-Context Learning and Semantic Alignment

- **原文：** <https://arxiv.org/abs/2611.38542v1> · [PDF](https://arxiv.org/pdf/2611.38542v1)
- **通读：** 已完成
- **范围：** v1 正文 §1–6、图 2–8、表 1–2、附录训练与评测口径。作者：Zihao Liu、Chunfeng Wang、Xinpan Meng、Siyi Lang、Yifan Bai、Xinyuan Chang、Zhiheng Ma。
- **官方补充：** [Primotion 项目页](https://primotion-ai.github.io/yuheng.github.io/)、[模型卡](https://huggingface.co/primotion-ai/Yuheng)、[推理跨版本核对](../repos/primotion-yuheng.md)。

§3 用带进度标注的参考关键帧定义任务进度坐标，查询帧逐次定位到该坐标；训练标签允许停顿或倒退。监督覆盖 16,321 条经审核的轨迹。§4.1 的 Yuheng Bench 含 90 个未见任务、1,101 条序列和 31,088 帧，其中未成功为 **659**（110 不完美、549 失败，另有 442 成功），这些类别由终点标注三段阈值定义。

图 4 / 表 1 中 27B 总体分 75.7%、4B 73.3%、GPT-6-Astra 75.5%、最佳其他开放对照 GRM 2.0 8B 64.9%；27B 与 4B 的帧级 MAE 分别为 9.8 与 11.3 个百分点。GPT-6-Astra 使用同样的参考提示，其他开放对照按原生接口运行，不应解释为统一输入条件下的所有任务排名。该分数也不是控制成功率。§5 的强化学习、数据筛选和停机属于下游使用方案讨论，不是新报告的闭环真机收益。

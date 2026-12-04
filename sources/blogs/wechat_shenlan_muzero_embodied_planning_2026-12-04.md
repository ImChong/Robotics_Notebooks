# 棋盘上封神的 MuZero ，为何在具身智能“惨退”

- **类型：** blog（技术解读；不是 MuZero 作者原文）
- **作者：** 深蓝具身智能
- **发布时间：** 2026-12-04 18:18（北京时间）
- **原文：** [微信公众号原文](https://mp.weixin.qq.com/s/MQp1j6bHbPHLZvg0Xgl1_A) · [用户提供的正文阅读入口](https://api.readgzh.site/rd?s=MQp1j6bHbPHLZvg0Xgl1_A)
- **核对范围：** 读完所给入口的正文，覆盖 AlphaZero 到 MuZero、价值导向建模、后继研究和机器人部署讨论；转述的算法及实验以对应论文核对。只保留阅读索引与证据边界，不转载全文或图片。
- **通读：** 已完成

## 阅读索引

- **主线：** 学习服务于选动作的模型，不要求像素重建。MuZero 本身的环境与结果见 [原始论文归档](../papers/muzero_arxiv_1911_08265.md)。
- **延展：** 文中按候选树搜索、连续轨迹优化和对象结构化表征组织讨论，分别可看 [Sampled MuZero](https://proceedings.mlr.press/v139/hubert21a.html)、[TD-MPC2](https://arxiv.org/abs/2310.16828)、[COMET](https://arxiv.org/abs/2606.14418)。
- **证据分层：** [价值等价原论文](https://arxiv.org/abs/2011.03506) 定义指定策略与函数集合上的 Bellman 更新一致；[MuZero 实证分析](https://arxiv.org/abs/2306.00840) 评估未见策略与先验作用。真机分层、物理校验、适应性预算是工程建议，不是原始 MuZero 的真机验证。
- **对 wiki 的映射：** [搜索规划式世界模型技术解读](../../wiki/entities/article-shenlan-muzero-embodied-planning.md)、[MuZero 原论文详情](../../wiki/entities/paper-muzero-planning-latent-dynamics.md)。

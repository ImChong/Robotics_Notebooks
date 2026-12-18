# ChatGPT for Robotics: Design Principles and Model Abilities

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2306.17582) · [arXiv 摘要](https://arxiv.org/abs/2306.17582)
- **核对范围：** arXiv v2 全文 25 页，正文 §§1–6，附录 A–D；核对 API 示范和格式反例、提示、额外案例及几何控制题。
- **通读：** 已完成
- **版本指纹：** SHA-256 `032be1d08ba644cc8795f3d8db4b7abfc17710b19181f1737d83c3365a438a0a`。
- **作者仓入口：** [PromptCraft-Robotics 固定提交](https://github.com/microsoft/PromptCraft-Robotics/tree/c75f0ee492aeb98c81beb5bff78369f05a2741f0)。已核其公开 HEAD 与 README；未核全量源码或权重，本轮不画运行调用时序。

## 核心摘录（归纳）

1. 方法：通过提示与高层函数库托底，让模型把意图翻译成约定好的机器人函数；不是语言模型直接控制关节。
2. 指标与条件：原文给出多种案例和 PromptCraft；是可行性案例，不是统一、可直接比较的通用机器人成功率排行榜。
3. 使用边界：生成代码不应直接获得真机权限；先校验允许动作、状态新鲜度和失败退出。

对 wiki 的映射：[微软 ChatGPT for Robotics：语言到机器人 API](../../wiki/entities/paper-chatgpt-robotics.md)。

## 全文复核

生成的程序持续调用感知 API 不等于语言模型每步都接收反馈。§3.3.2 Habitat 才把对象极坐标文本逐步回传模型，动作受限为距离和转角；§6 指出大多数示例对语言模型是开环的。

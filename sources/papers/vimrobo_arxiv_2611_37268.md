# VimRobo: Empowering Spatio-Temporal Reasoning over Long-Horizon Embodied Experience via In-Context Scene Relation Reconstruction

- **来源：** arXiv:2611.37268v1，2026-11-27（UTC）。
- **原文：** [arXiv 摘要](https://arxiv.org/abs/2611.37268v1) · [PDF](https://arxiv.org/pdf/2611.37268v1) · [原文 HTML](https://arxiv.org/html/2611.37268v1) · [项目主页](https://atomrecur.github.io/VimRobo/) · [作者源码](https://github.com/AtomRecur/VimRobo)
- **核对范围：** §2–4 记忆与检索、数据生成和训练；§5 NaVQA、RoboMemBench、消融与分解；核对日期 2026-12-02。
- **通读：** 已完成
- **源码核对：** [公开实现固定版本](https://github.com/AtomRecur/VimRobo/blob/6776af04d0ccf13eafdb7eb7be1c5e04cc8be075/inference/runtime.py)；记录入口和控制流，未复跑完整实验。

## 阅读定位

- §2–4 记忆与检索、数据生成和训练；§5 NaVQA、RoboMemBench、消融与分解。
- 数据与实现边界：公开的是记忆建库、推理和示例，不能据此声称训练全流程可复现。使用公开代码需要匹配索引中的嵌入模型；本文结果不是部署成功率。

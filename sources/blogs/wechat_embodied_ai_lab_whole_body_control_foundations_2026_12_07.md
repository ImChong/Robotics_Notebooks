# 具身智能研究室：现在运控基模大家都是怎么搞的？一篇文章带你看懂

- **作者：** 具身智能研究室（微信）
- **发布时间：** 2026-12-07 11:30（阅读副本所列）
- **链接：** <https://mp.weixin.qq.com/s/1yxDYpv9lGLqllco9Du6Qg>
- **阅读入口：** [ReadGZH 抽取副本](https://api.readgzh.site/rd?s=1yxDYpv9lGLqllco9Du6Qg)
- **通读：** 已完成
- **范围：** 从开篇至七节和末尾边界与评测小节，阅读副本正文和图注；微信直链未能通过文本抓取读取。副本用于确认综述内容，不作为各项目的原始研究证据。不转存原文或插图。
- **沉淀到 wiki：** [运控基模：训练、调用与纠偏](../../wiki/overview/humanoid-control-foundation-model-training-invocation.md)

## 阅读记录

文章区分底层训练与上层调用。训练关注参考跟踪、无监督行为表征或任务空间技能整合；调用关注整段参考、动作编码还是局部约束。随后按时机区分指令预筛选、运行时纠偏、训练期反传。末节对照共享权重、专项训练、固定接口的评测。这是技术分类，不是统一评测。

## 关键例证的一手资料

- [Figure：Introducing Helix 02](https://www.figure.ai/news/helix-02)：分层控制与 Figure 03 洗碗机演示。
- [SuperMimic 项目](https://supermimic.github.io/)及[论文](https://arxiv.org/abs/2610.28480)：可微动力学为策略提供训练梯度，不是部署时在线展开世界模型。
- [HANDOFF 论文](https://arxiv.org/abs/2606.06493)及[作者仓库](https://github.com/lzyang2000/HANDOFF)：将跟踪、行走和恢复教师蒸馏为任务空间条件的 MoE 学生。
- [HUMANO 论文](https://arxiv.org/abs/2611.41337)：以共享 SONIC 运动潜码接口比较各上层策略，不是对底层执行器的独立评测。

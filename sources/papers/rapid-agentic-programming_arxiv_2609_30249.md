# RAPID: Robot Agentic Programming from Demonstrations（arXiv:2609.30249）

> 来源归档

- **arXiv：** <https://arxiv.org/abs/2609.30249>
- **PDF：** <https://arxiv.org/pdf/2609.30249>
- **项目页：** https://yuyaoliu.me/projects/rapid
- **代码：** （截至 2026-09-26 项目页未列 GitHub）
- **开源状态：** 待发布
- **入库日期：** 2026-09-26
- **索引来源：** [公众号 12 篇清单](../blogs/wechat_embodied_station_12_papers_research_checklist_2026-09-26.md)

**摘要要点（arXiv abs 页，2026-09-26 核对）：** 从单次视觉人类示范自动推断可检验任务规格、动作原语与交互验证环境，编码 agent 生成—验证—修订机器人程序；对象中心关系程序表示，原语为轨迹优化程序；仿真八个接触丰富非抓取任务 + LIBERO-Pro 抓取任务，Franka 真机部署全部八个非抓取任务。

**对 wiki 的映射：** [paper-rapid-agentic-programming](../../wiki/entities/paper-rapid-agentic-programming.md)

## 官方原文核对

- **固定原文：** <https://arxiv.org/pdf/2609.30249v1>
- **核对范围：** §III–VII 的程序原语、仿真与真机方案、表 I–III 与结论。
- **通读：** 已完成

表 III LIBERO-Pro 不使用示范，RAPID 仅接收文字及 1 个调试场景，ASPIRE 使用每任务 15 个；libero-spatial 的任务扰动为 0.81 对 0.60，不能用来证明单示范模块的净收益。

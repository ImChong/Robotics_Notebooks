# Genie Master-Harness: An Embodied Continual Harness for Persistent Multi-Robot Work

- **类型：** paper
- **机构：** 智元机器人（AGIBOT Innovation (Shanghai) Technology Co., Ltd.）
- **作者：** JianHeng Song、Mingjie Pan、Yue Zhou 等（完整名单见 arXiv）
- **版本：** arXiv:2612.06958v1，2026-12-04 提交
- **原文：** [arXiv](https://arxiv.org/abs/2612.06958v1) · [全文 HTML](https://arxiv.org/html/2612.06958v1) · [PDF](https://arxiv.org/pdf/2612.06958v1)
- **配套一手资料：** [智元发布说明](https://agibot.com/news/newsroom/post-133) · [作者的 RoboDojo 案例记录](https://agirobot.feishu.cn/docx/RZT2dJKRxo7qiNxHKIIcyFzsnt0) · [RoboDojo 官方榜单](https://robodojo-benchmark.com/leaderboard#news)
- **核对范围：** v1 正文第 1–6 节、图 1–3、表 1–5、附录 A–H；重点交叉核对 EEP 接口、策略引导时间对齐、真机试验口径和仿真候选版本验收。
- **通读：** 已完成

## 核对笔记

1. §3 与附录 C/F：接口、示范标注与策略输入协同设计，并不联合训练编码智能体和动作策略。训练用子任务前缀中不同时间的标注图与当前观测、当前动作监督配对；部署保留最新可用提示，动作策略继续消费新观测。完成检测的两次连续判断属于同一次技能调用。
2. §4.2–4.4、表 1–2、附录 B–D/H：六项真机任务宏平均的完整成功率与按子目标打分的完成度分别报告。固定工位商品试验不含导航，未见商品结果来自两种分别训练的策略，各 25 次。便利店 24 小时记录说明任务持续到达和调度，不是无人工干预或吞吐量对照。
3. §4.5–4.6、附录 A/E/G：办公用品搜索实验研究上下文和经验记忆，不是在线更新策略权重。LIBERO-Pro 涉及不同检查点；RoboDojo 的候选程序以实际起始布局和预算匹配，人工授权最终接纳，成功标签和分数不作为执行输入。

## 实现开放边界

论文附录 A 报告了仿真入口和生成器运行语义，链接三条任务案例记录（匿名访问飞书入口进入登录页）；在论文与智元公开发布资料中未验证完整 Harness、真机控制部署代码、论文策略权重或可复现训练集下载。附录的结构与案例不是可运行发布。

## 对 wiki 的映射

- [Genie Master-Harness：持续多机器人作业的具身执行框架](../../wiki/entities/paper-genie-master-harness.md)

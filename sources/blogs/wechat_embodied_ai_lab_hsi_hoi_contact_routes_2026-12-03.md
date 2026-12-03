# 场景交互 HSI 与物体交互 HOI：人形机器人全身接触控制的六条技术路线

- **类型：** blog · 微信公众号技术策展。
- **作者及日期：** 具身智能研究室，2026-12-03 10:16（北京时间，提取页元数据）。
- **原始链接：** [微信公众号原文](https://mp.weixin.qq.com/s/x_uyqn87UNHvZ8M8WZsQJQ)。
- **可读入口：** [ReadGZH 提取页](https://api.readgzh.site/rd?s=x_uyqn87UNHvZ8M8WZsQJQ)。公众号直连返回 403；通过作者归属及原文链接明确的提取版读取。
- **核对范围：** 通读正文导语、六条路线及总结；用作者论文或机构项目页抽查代表案例。文章本身为路线综述，不是统一实验基准；不将图像或正文全文复制入库。
- **通读：** 已完成

## 核心提炼

1. 区分接触的两种任务角色：环境向机器人提供支撑，或机器人通过接触改变物体的状态。托箱、扶台或运动击打中，两者经常耦合。
2. 产生接触目标的入口可以是重定向后的示范、显式规划、任务奖励，或者已有技能的组合与适配；力觉/触觉和短时预测可以叠加在这些方法上。
3. 读硬件结果时把接触标签、目标力和实际力分开；把当前状态估计、执行偏差补偿和候选动作预测分开。文章中的工作并未使用同一任务和评分协议。

## 一手资料核对入口

- 示范：[VIRGO 原论文](https://arxiv.org/abs/2611.35328)；接触规划：[Leaning Over 原论文](https://arxiv.org/abs/2611.19100)。
- 强化学习：[PACE 普渡大学项目页](https://engineering.purdue.edu/cdesign/wp/pace/)（乒乓球，与同名 VLA 无关）；技能适配见 [SkillBlender 既有节点](../../wiki/entities/paper-loco-manip-161-077-skillblender.md)。
- 力接口与触觉：[Ctrl-F 原论文](https://arxiv.org/abs/2611.05507)、[WT-UMI 原论文](https://arxiv.org/abs/2606.13232)。
- 后果评估：[POINT 网球原论文](https://arxiv.org/abs/2611.36413)、[WB-RSI 原论文](https://arxiv.org/abs/2611.41697)。POINT 并非库内同名前缀的绳索击打论文。

## 对 Wiki 的映射

- [人形机器人全身接触：HSI 与 HOI 六条技术路线](../../wiki/overview/humanoid-hsi-hoi-six-contact-routes.md)
- [既有 Loco-Manip 接触五段链路](../../wiki/overview/loco-manip-contact-technology-map.md)：按数据到部署阶段组织；两篇互链而不合并。

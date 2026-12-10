# Route-Guided CBF-QP Repair（arXiv:2611.01713）
- **核对范围：** 已提取并核对 arXiv:2611.01713 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** Route-Guided CBF-QP Repair for Safe Vision-Language-Action Models
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2611.01713>
- **PDF：** <https://arxiv.org/pdf/2611.01713>
- **项目页：** <https://ckck12.github.io/Route-Guied-CBF-QP/>
- **代码：** <https://github.com/Ckck12/Route-Guied-CBF-QP>
- **入库日期：** 2026-11-04
- **线索来源：** [机器人做错了，奖励模型为什么还在加分？｜附代码与评测入口](../blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)（具身智能小站，2026-11-04）
- **一句话说明：** 检测短动作块中的受阻路径，生成绕障后重接原路线的软引导；保留硬安全约束，在SafeLIBERO里同时看避碰、完成与安全成功，避免只追求不碰撞。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-11-04）：仓库可达（git ls-remote）。项目页 HTTP 200。

## 核心摘录（公众号转述，未核验原文表格）

- 避开障碍后，回到原来的操作路线。
- 检测短动作块中的受阻路径，生成绕障后重接原路线的软引导；保留硬安全约束，在SafeLIBERO里同时看避碰、完成与安全成功，避免只追求不碰撞。
- 指标：公众号未给具体数字，本页不引用。

## 对 wiki 的映射

- [paper-route-guided-cbf-qp-repair](../../wiki/entities/paper-route-guided-cbf-qp-repair.md)
- [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../../wiki/overview/embodied-station-2026-11-04-57-papers-technology-map.md)

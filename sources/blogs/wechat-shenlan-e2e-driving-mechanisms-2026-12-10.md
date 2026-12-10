# 端到端自动驾驶技术路线详解：从建模原理看路线分野

- **类型：** blog / 技术解读，不是论文或量产系统技术规格。
- **作者：** 深蓝AI；编辑咖啡鱼，审核阿蓝。
- **发表日期：** 2026-12-10 17:32（北京时间）。
- **原文：** [微信公众号](https://mp.weixin.qq.com/s/BcMPDOdWrV5kB_aWp4yD_A) · [ReadGZH 正文转录](https://api.readgzh.site/rd?s=BcMPDOdWrV5kB_aWp4yD_A)
- **核对范围：** 阅读作者署名与正文第 1–5 节；转录有公式变量缺失，未把缺失公式、插图和通用延迟估计当证据。
- **通读：** 已完成

## 归纳与核对边界

- 文章从训练信号、候选轨迹表达、运行职责和约束位置解释路线差异。这些轴可以组合，并不是互斥的架构标签。
- 第 1 节将行为克隆和结构化场景规划分开。闭环中，策略自身动作改变后续状态分布，详见 [DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html) 与[闭环偏移](../../wiki/concepts/closed-loop-covariate-shift.md)。不能把单点回归易折中的情况推广到所有判别式规划器。
- 第 2–3 节比较连续候选生成与语言条件。参考 [DiffusionDrive 正式论文](https://openaccess.thecvf.com/content/CVPR2025/html/Liao_DiffusionDrive_Truncated_Diffusion_Model_for_End-to-End_Autonomous_Driving_CVPR_2025_paper.html) 和[Qwen-Drive-1.0 论文归档](../papers/qwen_drive_1_0_arxiv_2609_00111.md)。模型家族本身不决定步数、最坏时延或安全余量。
- 第 4–5 节区分预测、规划、验证以及训练时的回报。以 [GAIA-1 报告](https://arxiv.org/abs/2309.17080) 为例，动作条件视频生成不等于此系统已经拥有可独立验收的车端规划器。投影或规则筛查也只覆盖已编码的条件。

# Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation

> 来源归档（ingest · 人形 RL 身体系统栈 42 篇 · 第 07/42）

- **标题：** Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation
- **类型：** paper
- **系统栈层：** 01 数据 · 重定向 · 遥操作
- **机构：** CMU
- **项目/论文链接：** <https://human2humanoid.com/>
- **索引来源：** [具身智能研究室 · 42 篇 RL 运动控制长文](../blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md)（<https://mp.weixin.qq.com/s/hz9JXtJeUPRfUGzfD-pZuA>）
- **原始抓取：** [wechat_humanoid_rl_42_survey_2026-05-26.md](../raw/wechat_humanoid_rl_42_survey_2026-05-26.md)（Agent Reach + Camoufox）
- **入库日期：** 2026-05-26
- **一句话说明：** H2O 的完整名字是 Human-to-Humanoid。它要解决的问题很直接：能不能让一个人通过自己的身体动作，实时驱动一个人形机器人做全身动作，而不是只控制手臂或轮式底盘。

## 核心摘录（策展，非全文）

- **在身体系统栈中的位置：** 01 数据 · 重定向 · 遥操作，编号 **07/42**。
- **公众号导读要点：** H2O 的完整名字是 Human-to-Humanoid。它要解决的问题很直接：能不能让一个人通过自己的身体动作，实时驱动一个人形机器人做全身动作，而不是只控制手臂或轮式底盘。
- **读者动作：** 方法细节以论文 PDF / 项目页为准；总框架见 [人形 RL 身体系统栈](../../wiki/overview/humanoid-rl-motion-control-body-system-stack.md)。

## 对 wiki 的映射

  - （待交叉链接）

## 参考来源（原始）

- 微信公众号编译：[wechat_embodied_ai_lab_humanoid_rl_motion_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_rl_motion_survey.md)
- 姊妹篇 AMP 专题：[wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md](../blogs/wechat_embodied_ai_lab_humanoid_amp_motion_prior_survey.md)

## 原文复核（2026-12-07）

- **通读：** 已完成
- **原文版本：** [arXiv:2403.04436v1 PDF](https://arxiv.org/pdf/2403.04436v1)（10 页）
- **方法、实验和局限：** §III–V：特权策略先在仿真中筛查重定向后的 AMASS 动作，再用过滤后的动作训练可部署跟踪策略。§VI 与表 III/IV 使用未经清理的约 1 万段重定向 AMASS 做仿真测试；用 0.1%/100% 清理集训练得到 52.0%/72.5% 成功率，不能当作真机成功率。§VII 讨论特权状态与可测量状态落差、正则化及随机化折衷，以及 RGB 姿态估计的延迟与误差。
- **复核边界：** 仅核对论文报告与附录，不代表重跑了实验。

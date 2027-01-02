# Robota-PD 项目页归档

- **原始链接：** https://robota-ai.github.io/robota-pd/
- **论文：** https://arxiv.org/abs/2612.46308v1
- **机构：** 英伟达
- **官方家族仓库：** https://github.com/robota-ai/robota
- **核对日期：** 2026-12-31
- **已发布：** 技术报告、项目网页、互动回合 trace、评测表。界面可调 token/s 与视频重放倍速；不是独立实际真机延迟实验。
- **待发布：** 仓库 robota-pd/ README 明示 code & training scripts coming soon，未见 PD 权重链接或训练脚本。不能用家族中其他项目代码代替。
- **原文一致性：** 官网特权蒸馏 outcome 表为 teacher 成功学生失败才加轨迹奖励；双方成功为任务奖励。固定仓库 README 简表的双方成功说法与论文式 (5)(8) 不同，以正式公式为准。

[论文归档](../papers/robota_pd_arxiv_2612_46308.md) · [仓库核查](../repos/robota-pd.md)


- **2027-01-02 复核：** 重新获取官网文本，包括 Video/Idea/Fast/Lite/Results/Cite 与案例界面标注。确切 token 923、367；老师和学生同初态各8 rollout，教师对学生的额外信号只在成功状态不同且满足条件时产生。未见权重发布。此处未重新播放全部案例视频，不解释为实际硬件时延。

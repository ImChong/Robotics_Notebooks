# FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning

- **类型：** 作者技术报告
- **作者：** Xiyuan Yang、Lingjie Chen、Pinxin Liu 等（前三位同等贡献）；UIUC、University of Rochester、UT Austin、Meta、Stanford、UC Berkeley、独立研究者、Northwestern University。
- **版本：** 作者仓库记录 2026-12-04 发布的技术报告；未确认同名 arXiv 编号。
- **PDF：** <https://xiyuanyang45.github.io/FlashRobo/paper/FlashRobo.pdf>
- **256k 网页附录：** <https://xiyuanyang45.github.io/FlashRobo/appendix.html>
- **相关一手资料：** [项目页](../sites/flashrobo.md) · [代码归档](../repos/flashrobo.md)
- **核对范围：** 核对 15 页报告正文 §§1–8、附录 A/B 和网页附录 A1–A5（回合预算、成功率与计时重放）；PDF SHA-256 为 `1fba1a6d7ca3cfeef477d9c771d2942ac947566290f712d93fe0cdd1a0853414`。
- **通读：** 已完成

## 阅读索引

- §2 把推理、动作工具与仿真器分开：模型写末端位姿及夹爪 JSON，逆运动学由 harness 执行。回合预算含追加的观测，生成量统计则不含观测。
- §§3–4 从回合生成量、草稿接受率、每个解码步耗时拆分提速；约 14× 是不同阶段测量与换算的组合，非硬件对齐的整机实测。
- §§5–6、附录 A：64k 到 256k 时 PEAR 在部分任务追回成功率；RoboLab-120 是零样本仿真，不代表真机迁移已验证。
- 附录 B 说明 RoboDojo 破坏场景的失败可奖励 −0.25；并非所有失败一律为零。网页 A4 的 51% 对 7% 把记录回合分别按两套部署速度重计时。

## 对 wiki 的映射

- [FlashRobo](../../wiki/entities/paper-flashrobo.md)

# Gamma-Brain 官方 Bench2Dex 提交记录

- **类型：** site / benchmark submission
- **一手提交：** https://github.com/Bench2Dex/Bench2Dex-Leaderboard/pull/22
- **提交材料：** https://github.com/Bench2Dex/Bench2Dex-Leaderboard/blob/a471219/leaderboard/Gamma-Brain/README.md
- **结果 JSON：** https://github.com/Bench2Dex/Bench2Dex-Leaderboard/blob/a471219/leaderboard/Gamma-Brain/leaderboard_Gamma-Brain.json
- **逐回合日志入口（团队在PR中提供）：** https://huggingface.co/datasets/Bench2Dex/Leaderboard/discussions/24
- **官方榜单：** https://bench2dex.github.io/Bench2Dex-Leaderboard/
- **机构：** 伽马智能（Gamma Robotics）、中国电信人工智能研究院（TeleAI）
- **提交日期：** 2026-12-20，合并 a471219，提交者 ChenyouFan。
- **核对范围：** 团队PR正文、评测团队合并说明、README全文、结果 JSON 完整字段及104个任务-通道聚合结果，官方榜单；技术报告尚无、HF讨论24元数据确认2026-12-20合并（作者 Chenyou Fan），本次未读取全部5200条逐回合日志。
- **通读：** 已完成

团队声明单一多任务 WAM checkpoint，三路 RGB（头部双目左路+左右腕）、关节本体及语言；不使用触觉。Bench2Dex 3daaca9，26任务×四通道×各50回合，官方 seed、anchor、unseen split、执行预算及 reach_and_stop。提交者声称验证脚本 0 error/warning。聚合 JSON 的 codeUrl、weightsUrl、modelVersion、checkpoint 均 null。

复算 JSON：None 857/1300=65.92%；Equi.760/1300=58.46%；Inv.831/1300=63.92%；Full 876/1300=67.38%。总计3324/5200=63.9231%；LSCR80.8712%、Efficiency0.968396，综合0.45×SR+0.45×LSCR+10×Eff=74.84136。通道样本数一致，task macro 与总分母结果一致。并非真机成功率或真实推理频率。

2026-12-25 用户转发称5B、JEPA未来预测、第一视角灵巧先验、20Hz、圣诞包装真机短片；当时尚未定位发布者原始短片或报告。2027-01-01 已定位[作者公开视频](../videos/gamma-brain-christmas-demo.md)，仅确认包装演示，5B/JEPA/20Hz 等技术仍待正式报告。官方仓库组织 <https://github.com/Gamma-Robot> 当前无对应模型训练代码，团队PR注明相关 code/weights N/A。尚不可核实网络结构、训练数据及真机 I/O。

- [wiki 实体](../../wiki/entities/gamma-brain.md)

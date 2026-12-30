# BEHAVIOR Humanoid 项目与数据

- **链接：** <https://behavior-humanoid.stanford.edu/>
- **核对日期：** 2026-12-30
- **核对范围：** 官方首页可见文本完整（142425 bytes HTML）、50 任务链接、榜单表、发布记录、作者机构、代码与数据入口；未逐视频观看。
- **通读：** 已完成
- **论文：** <https://arxiv.org/abs/2612.44088>
- **代码：** <https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid> · <https://github.com/BEHAVIOR-Humanoid/BEHAVIOR-Humanoid-Policy>
- **数据：** <https://huggingface.co/datasets/Stanford-Behavior-Humanoid/BEHAVIOR-Humanoid> · <https://huggingface.co/datasets/Stanford-Behavior-Humanoid/Assets>
- **榜单：** <https://behavior-humanoid.stanford.edu/leaderboard/>

12 月 30 日官方新闻确认开放代码和数据。官网三场景的 XR1 SR 超市34.5%、办公室26.5%、餐厅35.5%，House、Warehouse、full-suite、generalization 暂无公布成绩。Hugging Face 数据 API 固定 c37b864f53b1c1e46a9cf85db1b8974849fe1d03：公开非门控，数据卡 MIT，共3923个文件条目、usedStorage 378466418891 bytes。独立读取全部50个任务的 meta/info.json，五场景各10项，共10000 episode、29022311 frame，全部 50 Hz、48D state /80D action，按帧数折算161.235h。元数据统计不是完整验证文件内容或重新采集。

- [wiki 节点](../../wiki/entities/paper-behavior-humanoid.md)

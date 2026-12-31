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

## 2026-12-31：公开数据版本复核

当前 HF commit `14888935679e8382add64706cc0ab18680aa929f`；commit API 标为 Initial release，当前可见历史仅这一项，存储 380,368,581,163 bytes（3923 file entries，早期 c37b864f 快照 378,466,418,891 bytes）。新 revision 50/50 `meta/info.json` 逐一下载成功：House、Office、Restaurant、Supermarket、Warehouse 各10任务，每任务200 episodes，合计10000、29,022,311帧，50Hz = 161.235h；所有 metadata 列出 left/right ego + wrist_left/wrist_right 四路 224×224 RGB，48D state、80D action。论文政策使用左 ego + 双腕，发布的额外右眼不能当成模型已使用。Benchmark/Policy/BHDDL 当前 commits 与 12/30 核读版本相同；arXiv 仍 v1。存储差异不能直接解释为追加轨迹，未下载并逐字节比较完整视频/parquet，因此不宣称样本内容完全相同。

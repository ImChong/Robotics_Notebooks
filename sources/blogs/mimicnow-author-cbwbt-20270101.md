# MimicNow 作者对 CBWBT 的 G1 全库仿真比较（2027-01-01 核对）

- **类型：** 作者公开研究更新（社交帖，非同行评审论文、非原始日志）。
- **作者：** Yen-Jen Wang（MimicNow 作者）
- **原帖：** <https://x.com/wangyenjen/status/2138627123590078530>
- **公开可读索引：** <https://www.nitter.gq/wangyenjen/status/2138627123590078530>（搜索索引返回同 ID 完整帖及 Yuyang Wang 转述；直接请求原 X、syndication 和该镜像 HTTP 403，未登录）。
- **核对范围：** 2027-01-01 搜索索引的作者全文及共同作者回复、MimicNow 官方 README 全库表；未能访问原帖页面、完整日志、适配脚本。引用保留为作者公开报告，不列入主节点 original。
- **通读：** 未完成

作者称在 G1 仿真用 CBWBT 的 94 KB 控制程序跟踪 129,514 段 BONES-SEED 动作，并分别在 CBWBT 与 MimicNow 环境记录 99.04%/0.902 与 96.94%/0.835 （成功率/return）；训练的 MimicNow 策略为 100%/0.954。对照差 2.10 pp（规则环境切换）、3.06 pp（同 MimicNow 环境），不反推具体完成整数。CBWBT 共同作者明确说是在仿真；[MimicNow 官方 README](https://github.com/wangyenjen/MimicNow) 已列训练库 129,514 段、十 seed 零失败及 normalized return 约0.954，不能当全库真机结果。作者未公开本轮原始 per-motion logs、适配条件或评估判据。G1 留出条件需与 CBWBT 原作者对初次留出结果后的共同修正说明同时读。

- [CBWBT](../../wiki/entities/cbwbt-heuristic-whole-body-tracking.md)
- [MimicNow](../../wiki/entities/paper-mimicnow.md)

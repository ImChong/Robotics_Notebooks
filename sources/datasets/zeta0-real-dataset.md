# ζ0 真机人形示范数据 / ζ0 Real-World Humanoid Dataset

- **数据源：** [SII-yizhichen/zeta0-real-dataset，固定提交](https://huggingface.co/datasets/SII-yizhichen/zeta0-real-dataset/tree/78cd6cce12e85faff5249dd77d374406180e61f8)，旧命名空间 SII-yizhi 跳转至此，2026-12-03 核对。
- **开放边界：** 文件列表公开且 API 标记未设门禁；数据卡仍注明许可及参试者/视觉内容授权待定，视频未匿名化。不把可访问解释为获准再分发或商用。
- **复核范围：** 核对数据卡和 API 清单中 7 个任务 ZIP、`SHA256SUMS`；未下载全量数据或验证 24.4 GB 文件内容。在线预览不可用，不等于 ZIP 丢失。
- **规模：** 主库 6 项共 668 回合、778,268 条记录；额外折纸箱 71 回合、94,141 条，共 739 回合、872,409 条记录。没有新增 benchmark 切分。
- **接口：** LeRobot v3，三路 640×480 RGB，逻辑状态 41 维（身体 29 + 双手 12），逻辑动作 76 维（SONIC 64 维运动 token + 双手 12）。50 Hz 的玩偶和纸箱保留拆分字段；其他五项为 30 Hz。每路视频应使用自身的 episode 文件索引和时间偏移，勿假定硬同步。
- **关联：** [论文](../papers/zeta0_arxiv_2611_29277.md) · [项目](../sites/zeta0.md) · [源码](../repos/zeta0.md)。

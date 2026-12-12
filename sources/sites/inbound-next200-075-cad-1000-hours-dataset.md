# CAD 1000 Hours（Markov AI）｜固定一手资料核对

- **类型：** sites
- **一手原文：** <https://huggingface.co/datasets/markov-ai/cad-1000-hours/raw/main/README.md>
- **核对范围：** 官方 CAD-1K Open v2 卡片：平台、七类软件、任务树、计时口径与许可。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

官方 v2 为 509 条 Windows 单显示器 CAD 任务，1,018.1229 小时、5,455 个公开任务对象、207.18 GiB；许可 CC BY-NC 4.0。时长以 metadata.total_duration_ms 为准，和视频帧数不是同一个聚合口径。

## 工程应用与适用边界

按 CAD 软件和原始任务拆分防止泄漏；同时以 deliverables 与 rubric 验收，不只对最终截图。

此版本已声明非商用许可，旧版摘要计数保留仅作历史。没有实物机器人状态动作，本次未下载全库。

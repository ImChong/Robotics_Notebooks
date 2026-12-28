# XR-Harness: Unified Embodiment Primitives for Physical Foundation Models

> 来源归档（paper / arXiv 全文核对）

- **标题：** XR-Harness: Unified Embodiment Primitives for Physical Foundation Models
- **类型：** paper
- **作者：** X Square Robot Team
- **arXiv：** [2612.26417](https://arxiv.org/abs/2612.26417)（v1 2026-12-16，本页核对 v2 2026-12-19）
- **原文链接：** https://arxiv.org/html/2612.26417
- **项目页：** https://x2robot.com/pages/xr-harness
- **代码仓库：** https://github.com/X-Square-Robot/xr-harness（**已开源**，MIT，含 `xr-brain/`、`xr-cerebellum/`、`rap-runtime/` 与 `./xr-harness` CLI）
- **机构：** 自变量机器人（X Square Robot）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v2 全文（第 1–6 节：Abstract、Introduction、RAP 三原语与声明级能力协商、Brain/Cerebellum/Watcher/Monitor 四角色与 ECP、原子上下文围栏方程 (4) 与可逆人类接管算法 1、物理时间轴全模态经验管线、RoboDojo 评测与结果幻觉审计、桌面真机冷启动/Monitor 压缩 Pareto/Trigger Router 与生产日志审计及 Conclusion），并核查项目页与 GitHub README。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **RAP（Robot Agent Protocol）三原语**：`Describe`（设备树/契约/坐标系/可用性）、`Read`（带源时间戳、时钟与坐标系溯源的实测观测）、`Write`（绑定 `contract reference` + `binding digest` 的指令与生命周期事件）；严格区分「指令准入—控制器完成—物理任务成功」，并用声明级协商为 VLA 返回 `Direct` / `Converted` / `Unsupported`。
2. **四角色跨时间尺度与 ECP**：`Brain`（慢速长周期全局意图与唯一长期记忆写者）、`Cerebellum`（高频 VLA/原生控制）、`Watcher`（子任务级快速判定触发器：ongoing/complete/recoverable/unrecoverable）、`Monitor`（纯观察无停机权，将视频压缩为事实编年史）；水平消息经 ECP（溯源信封、主收件人/被动观察者、优先级合并）。
3. **原子因果围栏与可逆接管**：提交计划修改必须满足 $K_u = K_t$（含 run、plan rev、step、runtime rev、authority epoch、correction episode）；配合快慢双路 Trigger Router 与同会话零重启人工接管（`e ← e+1`）。
4. **主要指标**：RoboDojo 252 回合四维均分/成功率：`GPT-6-Astra` **75.5 / 69.3%**、`GPT-6.3-Astra` **93.9 / 92.2%**（Memory 100.0%）、`DeepSeek-V4.1-Flash-1017` 29.8 / 22.0%、`1214` **45.9 / 37.7%**；真机冷启动 TTFA 513.3→154.7 s（3.3× 提速，Token -63.5%）；Monitor + 1 帧鲜读把 Brain Token 降 95.3%（系统总降 79.7%），F1 71.0%（0% FPR）；110 场生产会话中 15.1% 并发竞态被围栏安全拦下，33 次接管 8/8 零重启恢复（让权中位 690.5 ms，p95 5.52 s）。

## 对 wiki 的映射

- [XR-Harness 论文实体页](../../wiki/entities/paper-xr-harness.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)

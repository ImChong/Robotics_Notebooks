# Harness Robotic OS（arXiv:2609.11225）

> 来源归档（ingest）

- **标题：** Harness Robotic OS：面向四足闭环巡检的统一具身智能运行时
- **英文标题：** Harness Robotic OS: A Unified Embodied-Agent Runtime for Closed-Loop Quadruped Inspection
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.11225>
- **PDF：** <https://arxiv.org/pdf/2609.11225>
- **开源：** 截至入库日 **未见** 官方仓库（步骤 2.5：项目页/arXiv 未给出可运行代码链接）。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md](../blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)

## 核心论文摘录

### 1) 四层运行时

- runtime / skills / cognitive agent / business。
- **对 wiki 的映射：** [../../wiki/entities/paper-harness-robotic-os-quadruped-inspection.md](../../wiki/entities/paper-harness-robotic-os-quadruped-inspection.md)

### 2) 共享上下文 + 分层记忆

- 长时巡检状态管理。
- **对 wiki 的映射：** [../../wiki/entities/paper-harness-robotic-os-quadruped-inspection.md](../../wiki/entities/paper-harness-robotic-os-quadruped-inspection.md)

### 3) 住宅巡检闭环

- 导航-检测-告警-上报。
- **对 wiki 的映射：** [../../wiki/entities/paper-harness-robotic-os-quadruped-inspection.md](../../wiki/entities/paper-harness-robotic-os-quadruped-inspection.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页

## 固定原文核对

- **原文版本：** <https://arxiv.org/pdf/2609.11225v1>（15 页）
- **核对范围：** §1–9、技能门控和现场协议、表 1 及范围、失败模式与未来工作。
- **通读：** 已完成

表 1 的路径点可达 100%、户外定位误差 <10 cm 和避障响应 <200 ms 是住宅部署口径；报警 99% 衡量投递成功，不表示报警识别同等准确。

边界：数据来自特定住宅巡检环境与有限类别，分项证据不能扩展成任意建筑、长期运行或动态人群的安全保证。

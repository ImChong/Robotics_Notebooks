# InJePA: Intention-First Latent Planning with Coupled JEPA World Models for Visual Navigation

- **作者：** Siming Zhou、Bowen Ma、Ruiran Du、Pengcheng Zheng、Sheng Zheng、Dongshen Han、Zhijie Li、Wei Dong、Fan Mo、Chaoning Zhang（通讯）。
- **机构：** 电子科技大学、西安建筑科技大学。
- **原文：** [arXiv 2610.23896v2](https://arxiv.org/abs/2610.23896v2) · [HTML](https://arxiv.org/html/2610.23896v2) · [PDF](https://arxiv.org/pdf/2610.23896v2)。v1 于 2026-09-28 提交，v2 于 2026-11-27 修订。
- **作者代码：** [zhuxun132/InJepa](https://github.com/zhuxun132/InJepa)。
- **查阅日期：** 2026-12-07。
- **通读：** 已完成
- **核对范围：** v2 共 38 页，正文及附录 A–H。核对状态/意图/结果的区别、动作反馈、候选打分、仿真任务、真机分母与运行计时。

| 证据位置 | 内容 |
|---|---|
| §3、附录 C | 冻结视觉编码，Q 提局部目标、G 推断动作、F 预测结果；结果同时回流 Q 和 G；只执行胜出候选第一步 |
| 表 1–2、附录 A–B | 离线动作识别与仿真到达是两项不同评测；Clean150 为 11 栋楼的固定 150 个任务，不是官方 PointNav 清单 |
| 表 3、附录 G、表 26 | Lite3、5 个室内场景及 45 个不同任务；每方法 405 次重复试验，InJePA 274 次成功，LWM-CroCo 255 次 |
| 表 4、附录 D–F | 比较固定动作后评分、反馈给 G、反馈给 Q+G；长预测误差会累积，跨编码器对比的排名也不同 |
| 附录 H | 控制接口、规划预算、首步延迟与独占 GPU 的单任务规划计时，不能当作四足端到端控制频率 |

对应：[InJePA 知识详情](../../wiki/entities/paper-injepa.md)。

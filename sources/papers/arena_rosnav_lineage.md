# Arena-Rosnav 论文谱系（4.0 arXiv + 5.0 RSS）
- **核对范围：** 已提取并通读 arXiv:2409.12471 PDF 全文（`pdftotext`，35966 字符），核对核心方法、实验设定及开源/代码状态。
- **通读：** 已完成

> 来源归档（ingest）

## Arena 5.0（RSS 2025）

- **标题：** Demonstrating Arena 5.0: A Photorealistic ROS2 Simulation Framework for Developing and Benchmarking Social Navigation
- **类型：** paper（会议演示 / 系统论文）
- **PDF：** <https://5.arena-rosnav.org/arena5.pdf>
- **会议：** RSS 2025 — [program entry](https://roboticsconference.org/program/papers/92/)
- **项目页：** <https://5.arena-rosnav.org/>
- **入库日期：** 2026-09-30
- **一句话说明：** 第五代框架：Isaac 系照片级仿真接入、SOTA 社交导航 benchmark、扩展场景/任务生成；相对 4.0 强调可用性与效率的用户研究结果。

### 摘录要点（项目页 Abstract）

1. **Isaac Gym 完整集成** — 照片级仿真与更高效训练；保留随机环境、评测、ROS 2、规划器/机器人/API 模块。
2. **Benchmark** — 多难度世界与场景上评测 SOTA 社交导航策略；碰撞、到达时间、路径长度、个人空间、注视/被看见等社交指标。
3. **场景生成与任务规划** — 含 emergency/rescue 等可定制社交场景。

### 对 wiki 的映射

- [wiki/entities/arena-rosnav.md](../../wiki/entities/arena-rosnav.md)

---

## Arena 4.0（arXiv 2024，前代基线引用）

- **标题：** Arena 4.0: A Comprehensive ROS2 Development and Benchmarking Platform for Human-centric Navigation Using Generative-Model-based Environment Generation
- **arXiv：** [2409.12471](https://arxiv.org/abs/2409.12471)
- **年份：** 2024
- **一句话说明：** ROS 2 人机中心导航开发与 benchmark；生成式环境生成；5.0 项目页 BibTeX 仍引用此文作为系列延续。

### 对 wiki 的映射

- [wiki/entities/arena-rosnav.md](../../wiki/entities/arena-rosnav.md)

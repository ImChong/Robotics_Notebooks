# CoSiT: Construct, Simulate, and Transfer for Real-to-Sim-to-Real Robot Manipulation

- **原文：** [arXiv:2612.34071v1](https://arxiv.org/html/2612.34071v1)
- **日期：** 2026-12-21（投稿），2026-12-23（核对）
- **机构：** S-Lab, Nanyang Technological University；ACE Robotics
- **作者：** Yongwei Chen、Zexin He、Zhi Hou、Xingang Pan
- **核对范围：** HTML 全文 §1–6、图 1–11 图注、表 1–4、式 1–9、附录 A–F（场景复建、评测时间对齐、proxy 消融、数据审查、局限）；对照项目页和 CSV。
- **通读：** 已完成
- **对应节点：** [CoSiT](../../wiki/entities/paper-cosit.md)

## 摘录与映射

- §3/附录 D–E：DROID 记录动画重建采用 Franka URDF 与录制关节，物体动画估计轨迹而非物理 replay；成功 2,804 条、失败 1,140 条，3,944 对、819 组；场景隔离训练 778/3753、测试 41/191。映射：数据。
- §4：物理场景构建及有视频时拟合、三路 proxy 和固定外观首帧条件；历史潜变量 1/2/16、33 帧生成窗，训练 flow matching；探索记录跨 reset，冻结模型真机执行。映射：方法。
- §5/附录 A–C：191 对测试，全 AR 六指标领先，LPIPS 达 0.1622；10.4% 改善为单窗口 proxy 消融。真机四项一次/条件，121→46，1029.2→621.1 s；不计探索重置，瓶子 CoSiT 时间仅机械臂。真实探索上界 32 段、202.9 s。仅结果及协议，不是独立复现。
- 附录 E–F：事件时序、夹爪与物体相对位移、持握耦合分别检查；保留缺失、不可观测与覆盖率，现实物理参数估计和生成幻觉仍可能破坏反馈。映射：工程实践和局限。

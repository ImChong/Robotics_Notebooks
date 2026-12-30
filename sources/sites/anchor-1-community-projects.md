# Anchor 1 官方社区项目清单

- **类型：** site
- **链接：** [中文社区项目](https://archonrobotics.github.io/anchor/built_with_anchor.zh.html) · [英文文档](https://archonrobotics.github.io/anchor/built_with_anchor.html)
- **核对日期：** 2026-12-30
- **核对范围：** 中文页面完整列表及每项指向的官方论文、仓库、演示或使用指南；对已入库项目复核原文版本和当前代码提交。
- **通读：** 已完成

| 项目 | 一手入口与集成证据 | 知识页 |
|---|---|---|
| ATLAS | [论文附录 C，表 6](https://arxiv.org/html/2611.39194v1#A3)；固定任务 harness 比较 6 个 tracker；Anchor 1 仅在该试验的 Isaac Lab 中验证 | [ATLAS](../../wiki/entities/atlas-agentic-harness.md) |
| Skydive-Humanoid | [官方代码](https://github.com/ShengqianChen/Skydive-Humanoid/tree/a60710950c8411e6a84fbc8e4776c0219d756720) · [演示](https://shengqianchen.github.io/Skydive-Humanoid/)，提交与 12-26 归档一致，社区列的是模拟抓易拉罐，另有独立真机展示 | [Skydive-Humanoid](../../wiki/entities/skydive-humanoid.md) |
| Humanoid-Use Agent | [HUA-5P 的 Anchor 1 适配器文档](https://github.com/QiuQiuCave/Humanoid-Use-Agent/blob/8116eba872e18b7aa2ff940318a597fc42226f45/docs/anchor.md)；G1 MuJoCo 厨房任务回放 | [HUA](../../wiki/entities/humanoid-use-agent.md) |
| EMR | [官方遥操指南](https://github.com/Beat-in-our-hearts/EMR/blob/0fe882a498618c096c76ed56aa8296e94be064af/docs/TELEOP.md)，与 12-25 归档 v0.2.10 一致：五点 50 Hz ZMQ v5 + 200 Hz MuJoCo PD，EMR 未提供真机 DDS 与手部硬件驱动 | [EMR](../../wiki/entities/paper-emr-motion-retargeting.md) |

官方清单注明四项在仿真中的用法，因此不得视为四项真机验证；具体任务、控制器设置和开源范围以各项目的一手资料为准。

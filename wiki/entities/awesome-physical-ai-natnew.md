---
type: entity
tags: [curated-list, physical-ai, embodied-ai, vla, world-models, sim2real, robotics-foundation-models]
topic: [ecosystem]
status: complete
updated: 2026-12-07
related:
  - ../methods/vla.md
  - ../concepts/sim2real.md
  - ../methods/generative-world-models.md
  - ./awesome-physical-ai-aichr.md
  - ../comparisons/awesome-physical-ai-curated-lists.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ./lerobot.md
sources:
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/sites/awesome-physical-ai-natnew-github-io.md
original:
  - ../../sources/repos/awesome_physical_ai_natnew_readme_reading_pa7k2.md
summary: "natnew 维护的工程导向 Physical AI 资源地图：14 canonical 类别、~229 条目、MIT 仓库 + GitHub Pages 导航站。"
---

# awesome-physical-ai（natnew）

[`natnew/awesome-physical-ai`](https://github.com/natnew/awesome-physical-ai) 是一份 **工程导向** 的 Physical AI / Embodied AI 策展地图：用 **14 个 canonical 类别** 组织仿真器、数据集、VLA/RFM、World Models、Sim2Real、安全评估与生产模式，并配套 [在线文档站](https://natnew.github.io/awesome-physical-ai/docs/overview) 做快速定向。

## 一句话定义

**Physical AI 全栈导航 catalog** — README 为真源、docs 站为 Learn/Build/Deploy 路由层，覆盖从 CartPole 入门到 VLA/WM 前沿的 ~229 条资源。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Physical AI | Physical Artificial Intelligence | 感知–推理–行动闭环的物理智能 |
| VLA | Vision-Language-Action | 清单 RFM 区核心范式 |
| RFM | Robotics Foundation Model | 机器人基础模型条目 |
| Sim2Real | Simulation to Real | 独立 canonical 类别 |
| WM | World Model | 与 RFM 并列的 canonical 类 |

## 为什么重要

- **14 类 taxonomy + CI：** CONTRIBUTING 按 docs 站 14 类定义质量栏与 entry-count 检查，比扁平 awesome 更利于 **长期策展**。
- **部署视角完整：** 除 Manipulation/Locomotion 外单列 Safety、Governance、Production Patterns，适合 **研究 → 系统** 读者。
- **Quick start 路径：** README 给出 Gymnasium → MuJoCo → LeRobot → OpenVLA 的 staged 入门，降低「Physical AI 从哪读起」摩擦。
- **与 aichr 同名仓对照：** 见 [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)。


## 清单条目覆盖（2026-09-20）

两份清单合并去重后共 **384** 条，每条各有一页可点开（两清单同时出现 33 条）。

完整条目表见 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)；并集目录见 [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)。

## 核心结构

| 类别 | 侧重 |
|------|------|
| Simulators / Datasets / Benchmarks | 评测与数据 harness |
| RFM / World Models | VLA、通才策略、世界模型 |
| Manipulation / Locomotion | 任务向方法入口 |
| Sim2Real / Safety / Production | 迁移、鲁棒与运维模式 |
| Courses / Companies + 附录 | 学习路径与行业跟踪 |

**文档站：** Overview 用 Learn/Build/Deploy/Measure/Track/Practice overlay 路由；**docs 14 类优先于 README 扫描节**。

## 核心机制

- **条目单元：** README 每条为「名称链接 — 一句话说明」，部分带 `tags` 注释（如 simulator / open-source / research-only / commercial / production-ready / paper），可按许可与成熟度初筛。
- **两层结构：** 14 个 canonical 类别按「栈层」排列（Simulators → Datasets → Benchmarks → Evaluation → RFM / World Models → Manipulation / Locomotion → Sim-to-Real → Safety / Governance / Production → Courses / Companies），附录补书籍、教程、关键论文、综述、硬件、会议、社区。
- **路线路由：** Get Started 的 Choose your route 把读者分到 Foundations / Robot Learning / Foundation Models / Evaluation & Safety / Hardware 五条路线。
- **规模快照（推断）：** 上游 README 页首（2026-11-1）标注 257 条，本页正文的 ~229 条为 2026-09 快照，数字以上游为准。

## 源码运行时序图

**不适用**。本仓是 NatNew 的 Physical AI 资源目录，README 将仓库、课程和工具按主题归类。条目中的机器人应用分别由外部项目实现，清单本身没有对应执行入口。

> 核对依据（2026-12-07，静态阅读）：[`natnew/awesome-physical-ai@57063b67`](https://github.com/natnew/awesome-physical-ai/tree/57063b67b096a42b4e64bf624f409b0749b0a271) 的 [`README.md`](https://github.com/natnew/awesome-physical-ai/blob/57063b67b096a42b4e64bf624f409b0749b0a271/README.md)。

## 工程实践

1. 按 Quick start 走：Gymnasium CartPole → MuJoCo → LeRobot → OpenVLA；无需硬件，先仿真。
2. 选型时先看类别内条目的 tags，再到各自官方仓核版本与许可（列表本身不做项目页核查）。
3. 做评测 / 部署前交叉读 Evaluation Methodology、Safety & Robustness、Governance & Policy 三类，再到 Production Patterns 选 ROS 2 / MCAP 等运行栈。
4. 与 [aichr 清单](./awesome-physical-ai-aichr.md) 并读以补盲，见 [对比页](../comparisons/awesome-physical-ai-curated-lists.md)。

## 机制与架构图

```mermaid
flowchart TD
  Readme["GitHub README 真源（14 canonical 类别 + tags 与 CI 检查）"] --> Docs["docs 在线导航站（Learn / Build / Deploy / Measure / Track / Practice）"]
  Docs --> Routes["五条学习路由（Foundations / Robot Learning / Foundation Models / Evaluation & Safety / Hardware）"]
  Readme --> Stack1["底座与评测（Simulators -> Datasets -> Benchmarks -> Evaluation）"]
  Stack1 --> Stack2["模型与任务（RFM VLA / World Models -> Manipulation / Locomotion）"]
  Stack2 --> Stack3["迁移与落地（Sim-to-Real -> Safety / Governance / Production：ROS 2 / MCAP）"]
  QS["Quick start 路径（Gymnasium CartPole -> MuJoCo -> LeRobot -> OpenVLA）"] --> Stack2
```

## 局限与使用注意

- **README-first：** 完整条目仍在 GitHub README；docs 不重复全量列表。
- **非 SDK：** 无统一安装；LeRobot/Isaac Lab 等须跟官方仓核版本。
- **条目开源逐条核：** 列表不做项目页核查；复现前执行步骤 2.5。

## 关联页面

- [Upstar Robotics 增长榜](./upstar-robotics.md) — 按 Star 增长速度发现最新机器人仓库，补充静态策展地图的时效性
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [awesome-physical-ai（aichr）](./awesome-physical-ai-aichr.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [VLA](../methods/vla.md)
- [Sim2Real](../concepts/sim2real.md)
- [LeRobot](./lerobot.md)
- [Generative World Models (生成式世界模型)](../methods/generative-world-models.md)：清单将 World Models 列为与 RFM 并列的独立分类并梳理交互环境建模资源。

## 参考来源

- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/sites/awesome-physical-ai-natnew-github-io.md](../../sources/sites/awesome-physical-ai-natnew-github-io.md)

## 推荐继续阅读

- GitHub：<https://github.com/natnew/awesome-physical-ai>
- 文档 Overview：<https://natnew.github.io/awesome-physical-ai/docs/overview>

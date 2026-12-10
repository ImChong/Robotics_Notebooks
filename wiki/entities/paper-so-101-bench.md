---
type: entity
project_id: so-101-bench
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2026-12-08
arxiv: "2610.36420"
project: https://so101-bench.github.io/
code: https://github.com/5hadytru/so101_bench
related:
  - ./nvidia-so101-sim2real-lab-workflow.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-28-59-papers-technology-map.md
original:
  - ../../sources/papers/so_101_bench_arxiv_2610_36420.md
sources:
  - ../../sources/papers/so_101_bench_arxiv_2610_36420.md
  - ../../sources/repos/so_101_bench.md
  - ../../sources/sites/so-101-bench.md
  - ../../sources/blogs/wechat_embodied_station_59_papers_human_video_to_robot_experience_2026-10-28.md
summary: "SO-101 Bench（arXiv:2610.36420）：为 SO-101 建立数字孪生与语言条件空间操作基准，区分见过对象、未见实例和未见类别。"
---

# SO-101 Bench: Accessible Spatial Manipulation · 低成本机械臂的空间操作基准

## 一句话定义

Truman Hickok 用 Isaac Lab 重建一套 SO-101 桌面实验，测试策略能否按语言指令识别目标、执行抓取并满足空间约束，并用真机验证部分仿真结论。对应 [arXiv:2610.36420v1](https://arxiv.org/abs/2610.36420v1)。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 由图像与指令预测动作 |
| WAM | World-Action Model | 同时建模未来观测或其表示的策略 |
| MMRV | Mean Maximum Rank Violation | 度量仿真排名违背真机排名的程度 |
| PLAN / MEM | Planning / Memory subsets | 分别考察旋转后才能放入和遮挡后仍记得位置 |
| ROBUST | Held-out appearance subset | 未见背景和机械臂颜色的评估子集 |

## 为什么重要

熟悉物体抓得稳，不代表策略理解“放在两件物体之间”。基准把抓取、空间约束和物体新颖性拆开，并区分**排序一致**和**成功率数值一致**。前者可用于筛选检查点，后者仍需要真机抽验。

## 核心机制

- **任务与划分：** 装箱（一件、四件分开计分）、相邻摆放、中间摆放、定向移动。物体按 48 已见 / 43 未见实例 / 47 未见类别划分，后者 37 件保留不公开。
- **计分规则：** 用模拟器内物体状态验证目标位置、非目标扰动与接触。论文中成功条件须连续保持 5 秒；一般回合限时 30 秒，四件装箱 75 秒。外观泛化、旋转与遮挡子集可能重叠。
- **公平协议：** 学习策略用同一批 3,629 条仿真演示、每策略 4×A100 共 36 小时后训练；训练样本吞吐有别，不是能力上限对比。主榜 916 个回合按 15 单元等权汇总。

```mermaid
flowchart LR
  S["实景扫描、物体与双相机"] --> D["Isaac Lab 数字孪生"]
  H["任务族 × 物体划分"] --> D
  D --> R["加载布局并运行策略"]
  P["图像、指令、关节状态"] --> R
  R --> A["自动计分与 15 单元宏平均"]
  R --> T["45 个配对布局的真机复测"]
  A --> C["区分排名与绝对成功率"]
  T --> C
```

## 工程实践

- [操作任务](../tasks/manipulation.md)评估要保存初始物体姿态和失败原因，不能只记录成功回合；[VLA 接口](../methods/vla.md)依模型选对相机、初始帧、动作段长度与关节坐标。
- 公开仓提供 135 个验证回合、45 个跨域布局以及仿真/真机示教、资产和检查点入口。论文 §3.7 的 39 个选检查点回合、当前公开 135 验证集和 916 主榜不可混作一个集合；主榜含私有测试物品、外观等。
- 公开参考流程使用 Isaac Sim 5.1；LeRobot 适配器可借独立进程跨 Python 版本。作者仓许可以 Apache-2.0 为主，资产与模型看各自条款。

## 源码运行时序图

固定提交 `5hadytru/so101_bench @ 470e09e` 的 GR00T 回合入口为 `scripts/groot_eval.py`，后处理为 `scripts/score_eval.py`：

```mermaid
sequenceDiagram
  participant E as groot_eval
  participant S as Isaac Lab 环境
  participant P as GR00TRemotePolicy
  participant L as 回合日志
  participant C as score_eval
  E->>S: 读任务与配对布局后重置
  S-->>E: 返回双相机图像与关节状态
  E->>P: 根据使用的观测配置取得动作
  P-->>E: 返回队列中的下一动作
  E->>S: env.step
  S-->>E: 终止状态与成功字段
  E->>L: 写回合成功、原因和时长
  L->>C: 与任务 JSONL 按 trial_id 判分
  C->>C: 单元成功率宏平均与分层 bootstrap
```

## 实验与评测

| 设置 | 作者报告 | 边界 |
|---|---|---|
| §4 独立训练的 GR00T N1.6 | 对应 906 回合；仿真 409/906，真机 552/906；15 单元难度 Pearson 0.86 | 数据量和权重不同，不能把绝对差值归因于仿真 |
| §5 同权重跨域 | 5 个策略 × 45 布局；Spearman 1.00，MMRV 0；仿真高估约 9–31 个百分点 | 一个真机环境，不代表排序在其他平台仍相同 |
| 主榜 §6 | InternW0-Δ 61.4、Galaxea 0.5 60.8；Sol、PyRUA-Lean 与 Galaxea 合作是 83.2 | 组合不是单一 VLA；是 916 回合仿真宏平均 |
| §7 配对消融 | 直接工具 21/60，代码框架 40/60，加抓取交接 51/60，Galaxea 单体 32/60 | 挑选的 60 回合；LLM 思考期间不计控制时限 |
| §5 真机组合 vs. 单体 | 29/45 对 24/45，配对 McNemar p=0.30 | 不能把观察差距写成统计显著；见附录 B 的实际墙钟开销 |

## 结论

可用数字孪生筛选候选策略；要判断部署成功率和节拍，还要按相同布局、硬件协议和现实墙钟时长做配对真机试验。

## 局限与风险

现有证据限单臂刚体、少量同权重策略与单一真机环境。Agent 停机等待的时间不进任务控制时限。本文只用合成日志运行公开计分器，没运行模型、Isaac 仿真或硬件。

## 关联页面与其他工作对比

- [NVIDIA SO-101 Sim2Real 实训](./nvidia-so101-sim2real-lab-workflow.md)教离心管拾放和四类迁移手段；既不是 SO-101 Bench 的独立评测分数，也不共享数据或任务定义。
- [评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)与[仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)：用配对测试验证仿真排序是否有工程价值。

## 参考来源

- [原文核对](../../sources/papers/so_101_bench_arxiv_2610_36420.md) · [PDF](https://arxiv.org/pdf/2610.36420v1)
- [作者项目页](https://so101-bench.github.io/) · [源码、公开资产与验证集](../../sources/repos/so_101_bench.md)

## 推荐继续阅读

先读论文 §§4–5 及附录 A/B 的两套跨域设置，再从公开 135 回合验证集检查自己的策略接口。

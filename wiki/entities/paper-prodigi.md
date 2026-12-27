---
type: entity
project_id: prodigi
arxiv: "2612.41434"
status: complete
updated: 2026-12-27
tags: [paper, agentic, manipulation, bimanual, dexterous-manipulation, robot-learning]
summary: "ProDigi 用一次任务前准备自编写感知、运动规划及抓取工具，执行时通用模型发 15×57 关节目标；RoboLab-Dex 原评分 110/120、人工复核 113/120，五项真机 12/15；源码待发布，仿真暂停推理不能等同真机实时性。"
original:
  - ../../sources/papers/prodigi-arxiv-2612-41434.md
sources:
  - ../../sources/papers/prodigi-arxiv-2612-41434.md
  - ../../sources/repos/prodigi.md
  - ../../sources/sites/proception-1-product.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-agent-harness.md
  - ../tasks/bimanual-manipulation.md
  - ./robolab.md
---

# ProDigi：通用智能体驱动的双臂灵巧操作

## 一句话定义

在没有具体任务指令的准备阶段，通用模型基于机器人模型、相机标定以及工具契约先写并验证自身感知/运动工具；执行时读取多相机和关节反馈、生成有限时间的全身关节目标，再根据观测迭代修正。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DoF | Degrees of Freedom | 关节自由度 |
| FK | Forward Kinematics | 正运动学 |
| IK | Inverse Kinematics | 逆运动学 |
| SDK | Software Development Kit | 机器人工具接口 |
| SR | Success Rate | 按约定判定的任务成功率 |

## 为什么重要

与固定原语和端到端训练动作模型不同，它尝试把软件 Agent 的编程与测试能力用于不同本体和复杂操作，同时将运动执行、反馈及校验留在 harness/控制器。但一次准备、复用工具是否有收益，应与运动自由度、观察历史、基座模型、计算时间单独对照。

| 项目 | 信息 |
|---|---|
| 原文 | [arXiv:2612.41434v1](https://arxiv.org/abs/2612.41434v1)，2026-12-24 UTC |
| 机构 | Proception AI |
| 作者 | Sooyoung Kim、Nicolas Dickenmann、Sai Haneesh Allu、Daniel Wu、Jack Xu、Ankit Goyal |
| 本体 | Proception 1，论文控制 57 关节（左右各 5 臂+2 腕+20 指、共享腰 3） |
| 发布 | [官方发布仓库](https://github.com/Proception-AI/pro-digi) 仅演示与源码预告；[机器人产品页](https://www.proception.ai/product/pro/gen1) |

## 核心原理与流程总览

```mermaid
flowchart TD
    M["本体模型、限位、标定、工具契约"] --> P["任务前准备：写 Python 工具并测试"]
    P --> W["保存工作区和对话"]
    W --> F["每回合新副本"]
    D["语言任务与初始观测"] --> F
    F --> O["四帧多相机图像和实测关节角"]
    O --> A["Agent 调用感知、规划、抓取工具"]
    A --> C["目标限位、速度、可达性和净空检查"]
    C --> X["15 步 57 维关节目标交控制器"]
    X --> O
    X --> Y["物理任务结果与评测成功判据"]
```

- 准备：输入模型、标定、初始位姿、限位及工具；基线 8m40s 完成代码。各回合载入独立副本，不从前一回合获得经验。
- 执行：基线 Codex / GPT-6.3 Astra medium；四帧覆盖 0.8 s（相隔 4 个 15 Hz tick），每帧头摄 640×360、两腕摄 640×480、57 关节实测角。输出 15×57 关节目标矩阵，控制器执行 1 秒后返回新观测；默认动作块内部没有 Agent 即时中断。
- Harness 提供三角定位、腕可达、轨迹可行性、盒体净空、joint feedback、submit_actions、finish_episode 七类工具。论文附录 B 的 FK/抓取/视觉等 7 文件为片段，不是完整发布。
- 可选 execute_controller 在每个 15 Hz tick 读反馈、修改下一条命令或停止以触发重规划。如青柠案例在两次提升后的检查点比较指尖几何间隙和 44 mm 阈值，仅为局部示例，不是触觉通用分类器。

## 实验评测与对比

RoboLab-Dex 使用原 120 个 RoboLab-120 任务与指令，Newton 物理、Isaac Sim 渲染，把单臂 Franka 更换为双臂 Proception 1。每任务一回合、seed 0、推理期间暂停仿真。

| 配方 | 成功率 | Agent 等待中位 |
|---|---:|---:|
| 基线原评分 | 91.7%（110/120） | 4m30s |
| 基线人工复核 | 94.2%（113/120） | 4m30s |
| 保留准备、删官方控制软件 | 90.8% | 5m01s |
| 无准备、全部工具 | 75.8% | 4m37s |
| 固定腰 | 57.5% | 10m39s |
| 32 步动作块 | 93.3% | 3m45s |
| 固定 15 步 + controller | 95.0% | 5m04s |

人工修正仅三任务（两个 utensil 容器判定、一项 carton 完成状态）；保留原评分和复核评分。与单臂原 RoboLab 排行榜 89.2% 比较不是严格同本体算法对照。相同 agent 在 Franka 67/120、Proception 1 113/120；手、臂、腰、可达范围均不同，不能把差额全归因为灵巧手。模型 Astra 6.3 medium vs 6.2 medium 提高 27 项；Astra 6.3 low vs high 提高 17 项，各模型自行写工具，含准备与执行的共同变化。仅头摄/只最近帧各降至 89.2%，仅两腕摄维持 94.2%。

真机五任务各 3 次：垃圾分类 2/3、叠碗 3/3、罐放抽屉 2/3、香蕉入碗 3/3、按形状插块 2/3，总 12/15（80%）。零样本指没有对应任务示例，但有任务前通用准备。论文全部实验为作者报告，非独立复现。

## 工程实践与源码开放状态

| 条目 | 核验 |
|---|---|
| 官方项目发布 | [GitHub](https://github.com/Proception-AI/pro-digi/tree/e4c6340a0bceb7b7bc44655822c2aad4d211c4e8) 截至 2026-12-27 只有 README/演示 assets，明确待发代码 |
| 评测框架 | RoboLab-Dex/完整工具 workspace 未见公开；附录仅选段 |
| 源码运行时序图 | **不适用**（尚无可运行官方实现，不能从论文示意推断真实调用链） |
| 真实本体接口 | 产品规格称固定基座共 59 DoF，颈部 2 DoF 在论文中固定；硬件标称 1 kHz EtherCAT 臂/腰/颈，100 Hz 手及用户接口，与 15 Hz 论文动作时钟分开 |

对已有 SDK 可先构建离线模型、标定、限位测试并检查观测与命令同帧坐标，再由独立实时执行层兜住触碰/超时。论文中 33 姿态净空检查得到估计 18.6 mm 的局部例子，不足以证明碰撞安全。官方产品有触觉皮肤，但论文未向 Agent 提供直接触觉数据。不能把产品硬件功能当已部署策略验证。

## 局限与风险

Agent 等待数分钟，仿真暂停遮蔽真实的物理时间；单次动作块内滑移、错误抓取、校准小偏差都可能导致失败。真实操作样本少，模拟手指穿透/开手粘连被作者推测与 Newton 接触设置有关，并未独立确认；本体变化的受控证据不足以外推移动人形。尚无源码、checkpoint 或 benchmark 复现入口，不能用论文选段冒充可运行代码。

## 结论

ProDigi 展示通用 Agent 可控双臂多指硬件的可行性，但其重要结果是任务前工具准备、可动腰和基座模型能力的相对贡献，不是实时灵巧操作已解决。

- 保留 110/120 原评分与 113/120 人工核验两个口径。
- 动作 15 Hz、Agent 一秒动作块及分钟级实际等待应分别报告。
- 将准备时间与运行时间分离；实际部署优先明确实时反馈、独立保护与可取消执行。
- 等官方代码和 RoboLab-Dex 发布后再做同本体、多个 seed 复现，目前仅代表研究证据。

## 关联页面

- [Agentic Manipulation Policies](../methods/agentic-manipulation-policies.md)：在线编程与执行闭环。
- [Robot Agent Harness](../methods/robot-agent-harness.md)：明确感知、执行和反馈工具契约。
- [双臂操作](../tasks/bimanual-manipulation.md)：双臂、多指和共享腰的协同及安全边界。
- [RoboLab](./robolab.md)：基准原始任务与本体区别。
- [Agentic Robotics 纵深](../../roadmap/depth-agentic-robotics.md)：Stage 2 在线编程范式与 Stage 5 暂停物理环境评测。

## 参考来源

- [论文全文核读](../../sources/papers/prodigi-arxiv-2612-41434.md)
- [官方发布仓库核查](../../sources/repos/prodigi.md)
- [Proception 1 官方硬件页](../../sources/sites/proception-1-product.md)

## 推荐继续阅读

- [论文 §2、附录 A–C](https://arxiv.org/html/2612.41434v1) 对照 [官方产品规格](https://www.proception.ai/product/pro/gen1)。

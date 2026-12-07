---
type: entity
tags: [paper, vln, navigation, vla, agentic, pku, sjtu]
status: complete
updated: 2026-12-07
institutions: [adelaide, pku, sjtu]
project_id: navgpt-3
arxiv: "2610.10787"
project: https://metacognitionai.github.io/NavGPT3/
code: https://github.com/metacognitionai/NavGPT-3
related:
  - ../tasks/vision-language-navigation.md
  - ../overview/vln-open-source-repro-paradigms.md
  - ../methods/vla.md
original:
  - ../../sources/papers/navgpt3_arxiv_2610_10787.md
sources:
  - ../../sources/papers/navgpt3_arxiv_2610_10787.md
  - ../../sources/sites/navgpt-3.md
  - ../../sources/repos/navgpt-3.md
summary: "NavGPT-3 将语言模型规划与导航 VLA 经分层 harness 和线程运行时连接，分别在 VLN-CE 仿真和 Go2 真机上评测；仿真评测代码与 VLA 权重公开，Unitree 部署实现待发布。"
---

# NavGPT-3：分层运行时连接导航推理与动作

英文标题：NavGPT-3: Harnessing Context in a Hierarchical Navigation Runtime

## 一句话定义

NavGPT-3 用导航 harness 和线程调度连接语言模型规划、空间工具与 NavGPT VLA，使长程推理与较快的动作执行协同。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLN | Vision-and-Language Navigation | 语言指令条件下的视觉导航 |
| VLA | Vision-Language-Action | 视觉、语言条件下生成动作的模型 |
| SR | Success Rate | 导航成功率 |
| nDTW | normalized Dynamic Time Warping | 归一化路径一致性指标 |

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 阿德莱德大学澳大利亚机器学习研究所；Metacognition；澳大利亚国立大学；Roblox；北京大学；上海交通大学；北卡罗来纳大学教堂山分校；新南威尔士大学 |
| 论文 | [arXiv:2610.10787](https://arxiv.org/abs/2610.10787v2) · [全文 HTML](https://arxiv.org/html/2610.10787v2) · [PDF](https://arxiv.org/pdf/2610.10787v2) |
| 任务 | R2R-CE、RxR-CE 视觉语言导航 |
| 资源 | [项目页](https://metacognitionai.github.io/NavGPT3/) · [代码](https://github.com/metacognitionai/NavGPT-3) |

## 为什么重要

长程规划不必阻塞短周期的移动与保护，而动作层返回可核查的路线证据，允许上层回退与修正。

## 核心机制

Planner 结合观测、路线状态、空间工具和执行反馈，选择直接使用工具或委派 VLA 导航。运行时为推理、行动与监控线程分配独立上下文、工具和权限，并通过中断与运动控制权切换处理事件。VLA 在 19.28M 样本上训练，利用首帧与后续帧的场景变化分配视觉 token；一次预测八个路点，每步只执行首个，再根据新观测规划。任务终止由 Planner 决定，单次 VLA 委派结束不等于导航完成。

## 流程总览

```mermaid
flowchart LR
    O["指令、观测与路线历史"] --> H["Harness：构建上下文与校验工具"]
    H --> P["Planner：直接使用工具或委派 VLA"]
    P --> V["VLA：视觉 token 分配与路点预测"]
    P --> R["运行时：调度与运动权限"]
    V --> R
    M["真机 LiDAR 保护监控"] --> R
    R --> C["末端命令过滤与运动执行"]
    C --> E["路点图像、地图与执行状态"]
    E --> H
```

附录 B 把运动权限做成带版本的单一授权：停止事件撤销当前权限，不必等待模型完成推理；恢复须清除停止状态、更新观测并获得新授权。LiDAR 属于保护监控，不是导航 VLA 的输入。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as navgpt launch
    participant Env as Habitat 环境服务
    participant VLA as NavGPT VLA 服务
    participant Planner as Planner 和 harness
    CLI->>Env: 启动环境服务
    CLI->>VLA: 启动推理服务
    CLI->>Planner: 启动评测
    Planner->>Env: 获取观测与执行动作
    Planner->>VLA: 委派导航推理
    VLA-->>Planner: 返回预测路点
    Planner->>Env: 执行当前步并获取反馈
    Env-->>Planner: 返回观测与结果
    Planner-->>CLI: 保存轨迹和评测结果
```

README 也提供分别启动 `navgpt.environment`、`navgpt.vla` 后运行 `navgpt run` 的路径；此图对应官方仓库的 `navgpt/launch.py`、`navgpt/planner/runner.py` 和 `navgpt/planner/tools/mcp_tools.py` 仿真链路，不代表已发布 Unitree 部署实现。

## 评测与局限

| Val-Unseen | VLA 8B 单模型 SR | 完整系统 SR |
|------|------|------|
| R2R-CE | 76.94% | 81.51% |
| RxR-CE | 82.39% | 90.43% |

项目页说明上述完整系统采用 GPT-6 Astra 作为 Planner。论文将 RxR-CE 的 90.43 SR 与人类 90.4 SR 对照，但项目页注明人类研究采用离散导航，设置不同，不宜视作严格同条件比较。论文报告 VLA 单步 0.5–1 秒、语言模型决策 3–19 秒，属于高层决策响应时间，而非电机控制周期。

### Go2 真机：看调度与保护，而非把仿真成功率外推

v2 §4.8 采用 Go2 前视单路 RGB，和仿真四视角不同；机载配置在 Jetson Thor 上用 TensorRT/FP8 跑 4B VLA，高层 Planner 仍为独立托管服务。匹配比较固定模型、工具、LiDAR 事件与速度限制，按场景分别计分；每条件每场景 30 次（5 条路线 × 3 个事件时机 × 2 次）。

| 指标（表 10） | 串行＋排队处理 | 重叠执行＋优先保护 |
|---|---:|---:|
| 路线修正成功率 | 73.3% | 83.3% |
| 触发至实测停止 p95 | 1840 ms | 180 ms |
| 已接收过期指令的试验 | 8/30 | 1/30 |
| 恢复成功率 | 60.0% | 80.0% |

180 ms 是该实验的物理停止 p95，不是推理延迟或安全保证；仍有 1/30 次接受了旧指令。玻璃门案例是通过已打开的门，不是开门或完全静止。上述为作者报告，未重新执行仿真或真机试验。

## 与其他工作对比

- **对 [NaVILA](./paper-notebook-navila-legged-robot-vision-language-action-model.md)：** 二者都是分层导航：NaVILA 由高层 VLA 输出「前进 75 cm」等中层命令、RL locomotion 执行关节控制；NavGPT-3 在 VLA 之上再加语言模型 Planner 与线程运行时，负责工具调用、委派与中断。
- **对 [NaVid](./paper-vln-10-navid.md) 一类端到端导航 VLA：** NaVid 仅依赖 RGB 视频流直接输出底层动作；NavGPT-3 的 VLA 单模型与完整系统 SR 对照（R2R-CE 76.94%→81.51%）显示外层 Planner 的增益，但完整系统使用项目页所述的 GPT-6 Astra 作为 Planner，增益与该 Planner 绑定。
- 范式定位可对照 [VLN 四范式开源复现策展](../overview/vln-open-source-repro-paradigms.md)：NavGPT-3 横跨「语言中枢」与「导航 VLA」两条范式。

## 结论

**分层导航运行时能靠并发调度与带版本运动授权降低真机响应停机延迟，但高层成功率仍与所用 Planner 强绑定。**

1. **分离推理线程、动作执行与物理保护** — 在 Go2 真机对照中，重叠执行加优先保护将触发到停止的 p95 由 1840 ms 降至 180 ms，过期指令接收由 8/30 降至 1/30，路线修正成功率由 73.3% 升至 83.3%。
2. **消融架构时必须固定外部 Planner** — R2R-CE 上 VLA 8B 单模型 76.94% 与完整系统 81.51% 的差距依赖 GPT-6 Astra 托管规划，不能把 Planner 能力直接算作 VLA 自身提升。
3. **区分开源仿真闭环与真机部署缺口** — 官方已开放 Habitat 仿真评测、harness 与 4B/8B 权重，但 Unitree ZEOS 真机部署实现尚待发布，且离散人类参照不可直接与连续导航 SR 混比。

## 工程实践与局限

分层运行时为语言推理与导航动作提供了可中断、可反馈的接口；对比时要把体系结构与具体 Planner 的作用区分开。

- 对照实验应固定数据划分、Planner 和 VLA 配置，避免混淆不同系统。
- 复现需取得 Matterport3D 场景权限并准备 GPU、权重及评测数据。
- 官方公开 VLA 推理、harness、仿真评测与权重；Unitree 部署代码尚待发布，不能据此假定真机部署可直接复现。
- 短响应时间不能替代底层安全控制与真机测试。

## 关联页面

- [视觉语言导航](../tasks/vision-language-navigation.md)
- [VLN 四范式开源复现策展](../overview/vln-open-source-repro-paradigms.md)
- [VLA 方法](../methods/vla.md)

## 参考来源

- [论文归档](../../sources/papers/navgpt3_arxiv_2610_10787.md)
- [项目页归档](../../sources/sites/navgpt-3.md)
- [官方仓库归档](../../sources/repos/navgpt-3.md)

## 推荐继续阅读

- [官方 README 与复现步骤](https://github.com/metacognitionai/NavGPT-3)

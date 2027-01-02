---
type: entity
project_id: video2world-coding-agents-benchmark
tags:
  - paper
  - benchmark
  - coding-agent
  - video-to-simulation
  - world-model
status: complete
updated: 2027-01-02
arxiv: "2610.04432"
project: https://aetherlabsai.github.io/Video2World
code: https://github.com/AetherLabsAI/Video2World
related:
  - ../concepts/video-as-simulation.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ./paper-physimcode-physics-video-to-code.md
  - ../overview/embodied-station-2026-10-13-34-papers-technology-map.md
original:
  - ../../sources/papers/video2world_coding_agents_benchmark_arxiv_2610_04432.md
sources:
  - ../../sources/papers/video2world_coding_agents_benchmark_arxiv_2610_04432.md
  - ../../sources/repos/video2world_coding_agents_benchmark.md
  - ../../sources/sites/video2world-coding-agents-benchmark.md
  - ../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md
summary: "Video2World（arXiv:2610.04432）：把视频到仿真视为可执行软件任务，同时检查几何、动力学与任务完成；视觉还原更好不保证交互更可靠。"
authors:
  - "Jinzhou Tang"
  - "Zijun Zhang"
  - "Jing Yang"
  - "Yuchen Yan"
  - "Kun Zhou"
  - "Lingjun Mao"
  - "Ruobing Han"
  - "Jinglin Cao"
  - "Wenpeng Xu"
  - "Lukun He"
  - "Minghao Fu"
  - "Fan Feng"
  - "Biwei Huang"
---

# Video2World（arXiv:2610.04432）

**Video2World**（*Video2World: Benchmarking Coding Agents for Interactive World Modeling from Embodied Videos*，[arXiv:2610.04432](https://arxiv.org/abs/2610.04432)，[项目页](https://aetherlabsai.github.io/Video2World)，[代码](https://github.com/AetherLabsAI/Video2World)）来自 [具身智能小站 2026-10-13 盘点](../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)，属「世界模型与仿真」组。

> 署名核对（2027-01-02）：[arXiv:2610.04432v3 作者元数据](https://arxiv.org/abs/2610.04432v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**把视频到仿真视为可执行软件任务，同时检查几何、动力学与任务完成；视觉还原更好不保证交互更可靠。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| V2W | Video-to-World | 视频到世界建模 |
| Agent | Coding Agent | 编码智能体 |
| Sim | Simulation | 仿真 |

## 为什么重要

- 评编码智能体建世界，必须跑交互。
- 开源结论：**已开源**（步骤 2.5，2026-10-14）。仓库可达。
- 同期同组工作见 [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.04432](https://arxiv.org/abs/2610.04432) |
| **开源** | **已开源** |
| **要点** | 基准 + 执行检查。 |
| **文内指标** | 以原文为准。 |

## 源码运行时序图

以下为按仓库入口（`AetherLabsAI/Video2World`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as AetherLabsAI/Video2World
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 Video2World 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

**原文证据核对：** 代码智能体根据单条演示生成可运行的仿真场景；完成示范交互不必然意味着重建的物体位置、关节与接触响应正确。案例中，碗位置偏移仍可能通过容纳判据。

- 以原文为准。
- **读法：** 历史索引用于导航；这里的评测口径与原文证据核对段以固定版本为准。

## 与其他工作对比

- 横向索引见 [失败导向采集与可组合世界动作模型：具身智能小站 10-13 期 34 篇阅读坐标](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**视频→仿真评测的核心是可执行与可交互，而非画面相似。**

1. 开源边界：**已开源** — 仓库可达。
2. 核心机制：基准 + 执行检查。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

将重建几何、演示回放和交互条件分别验证，校正相机坐标、机器人手眼及物体参考；检查替代动作再谈外推。

## 局限与风险

比较结果依赖完整的模型、脚手架、工具预算及执行策略；不是纯模型排名。单条视频不能验证未见物体或反事实交互。

## 关联页面

- [video-as-simulation](../concepts/video-as-simulation.md)
- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [paper-physimcode-physics-video-to-code](./paper-physimcode-physics-video-to-code.md)
- [embodied-station-2026-10-13-34-papers-technology-map](../overview/embodied-station-2026-10-13-34-papers-technology-map.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页属 ② 预测保真度层的「视频→仿真」变体：几何、动力学与任务完成分开评，视觉还原好不蕴含交互可靠
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：以可执行仿真任务为评测协议检验编码智能体从具身视频构建交互世界模型的能力。
- [Robot Simulation Scene Generation · 机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：要求智能体从视频观测恢复可重置、具备正确几何与动力学约束的交互仿真场景。

## 参考来源

- [video2world_coding_agents_benchmark_arxiv_2610_04432.md](../../sources/papers/video2world_coding_agents_benchmark_arxiv_2610_04432.md)
- [wechat_embodied_station_34_papers_mulligan_2026-10-13.md](../../sources/blogs/wechat_embodied_station_34_papers_mulligan_2026-10-13.md)
- [arXiv:2610.04432](https://arxiv.org/abs/2610.04432)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.04432)
- [项目页](https://aetherlabsai.github.io/Video2World)
- [https://github.com/AetherLabsAI/Video2World](https://github.com/AetherLabsAI/Video2World)

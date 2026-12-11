---
type: entity
project_id: navrelay
tags: [paper, navigation, vln, agentic]
status: complete
updated: 2026-12-10
arxiv: "2612.10984"
summary: "将可中断技能调用与语言阶段推进解耦，利用共享执行记忆及按技能分类的证据校验协调跟人、沿路线行走和找物。"
original: ../../sources/papers/navrelay_arxiv_2612_10984.md
sources:
  - ../../sources/papers/navrelay_arxiv_2612_10984.md
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/robot-agent-harness.md
  - paper-navgpt-3.md
---

# NavRelay：组合式导航中何时切换技能 | NavRelay: Knowing When to Switch Skills in Compositional Navigation

## 一句话定义

NavRelay 是组合式导航执行框架：控制器返回只是复查时机，只有规划器判断语言阶段完成，且 Harness 核验所引证据与执行日志一致，机器人才能交接技能或结束任务。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| PASS | Progress-Aware Skill Scheduling | 进度感知技能调度：委派可中断的动作批次，在边界或异常处复查进度 |
| SCEP | Skill-Conditioned Evidence Protocol | 根据当前技能核对完成请求所引用的执行证据 |
| SR | Success Rate | 在最终目标区有效停止的回合比例 |
| CSR | Compositional Success Rate | 所有子任务按序完成的回合比例，不要求满足最终 STOP 判据 |
| SPL | Success weighted by Path Length | 将到达成功与路径效率结合的指标 |

## 为什么重要

[视觉语言导航](../tasks/vision-language-navigation.md)从单任务走向多步组合时，「跟丢了」「建议到达」或「看过目标」都不能直接代表用户约定的条件已满足。比如，人已被短暂遮挡，并不证明其到卧室后停下。将判断与动作返回分开，是[机器人 Agent Harness](../methods/robot-agent-harness.md)设计中可复用的接口约束。

## 核心机制

1. 高层将指令拆成有序阶段，每个阶段记录技能、局部指令和可观察的完成条件。当前阶段限制专用工具，但共享定位与进度数据继续可用。
2. PASS 委派带预算和中断条件的动作批次，返回时把实际轨迹和观测写入记忆，供规划器选择继续、恢复或请求完成。
3. 跨技能共享记忆包含带轨迹索引的路段账本和命名位置、共享栅格图、带时戳的动态目标样本。短期运动外推只用于重新找人，不构成被要求事件已发生的证据。
4. SCEP 跟人检查目标绑定及当段的时序观测；路线检查路段引用与实际位移边对应，语义顺序仍由规划器判断；找物的 Inspect–Stop 绑定当前帧、环境步和位姿，移动后需重查。校验失败时保留当前阶段。

## 流程总览

```mermaid
flowchart TD
  A["指令拆解：技能、局部目标、可观察条件"] --> B["PASS 委派可中断动作批次"]
  B --> C["归档实际轨迹、观测与进度"]
  C --> D{"规划器如何判断进度"}
  D -->|"继续或恢复"| B
  D -->|"请求完成并引用证据"| E{"SCEP：证据与执行记录一致？"}
  E -->|"不一致，保留阶段"| B
  E -->|"一致且还有阶段"| F["继承共享记忆，切换技能"]
  F --> B
  E -->|"一致且是末阶段"| G["发出 STOP"]
```

## 工程实践与局限

验收分别收集「技能返回」「有证据的阶段完成」和「有效 STOP」，并保留带时戳的反馈，避免只凭终点指标调试。本文使用 GPT-6 Astra 规划和 NavGPT3-8B 导航；语义完成仍由规划模型判断，证据格式合格不是语义正确或现场安全证明。截至核对，未见官方 NavRelay 可执行代码，流程图依据论文而非源码时序。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 实验与评测

- **组合导航（表 II）**：OmniNavBench 固定 100 回合，GRScenes / Isaac Sim / Aliengo。NavRelay 的 SR/CSR 为 **61%/23%**，[NavGPT-3](paper-navgpt-3.md) 为 **50%/4%**，同框架直接组合 NavRelay-Simple 为 **35%/12%**。CSR 与最终 STOP 判据独立，不能用 23% 表示两者均达标。
- **中间阶段（表 IV）**：按序通过中间子任务为 **180/302**，直接组合为 **128/302**；所有中间阶段均按序通过是 **26/74** 对 **14/74**，仅统计具备完整中间几何标注的回合。
- **最终停止（表 V）**：有效 STOP 占已记录 STOP 的 **61/66**（92.4%），NavGPT-3 为 **50/91**（54.9%）。若同时要求遵守子任务顺序，分母改为全 100 回合，分别为 **19/100** 和 **2/100**。再要求首次符合资格进入 2 米目标区后 5 秒内有效停止，NavRelay **6/100**；为仿真时间回溯分析。
- **附加与真机**：作者另测 R2R-CE、RxR-CE、MP3D-OV、HM3D-OVON、EVT-Bench；五项的单技数据不能替代组合成功率。室内 D2 Max 使用前视 RGB 与 LiDAR 地图展示跟人、路线和物体搜索交接，未报告可与仿真横比的真机成功率。

## 对比与选型

与直接拼接技能相比，收益主要体现在按序推进与停止口径，不是所有指标都更好。表 II 的 SPL 为 **7.86**，低于 NavGPT-3 的 **10.01** 和 NavRelay-Simple 的 **9.10**。表 III 累加实验中，加入记忆后 SR 由 **35%→49%**，加入 SCEP 后 CSR 由 **14%→23%**；累加顺序固定，不宜将阶段差值视为各模块完全独立的贡献。

## 结论

对组合任务，更有用的验收问题不是「机器人到没到」，而是「它是否按正确顺序完成了条件，并在正确时刻停下」。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [视觉语言导航](../tasks/vision-language-navigation.md)
- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [NavGPT-3](paper-navgpt-3.md)

## 参考来源

- [NavRelay 一手原文归档](../../sources/papers/navrelay_arxiv_2612_10984.md)

## 推荐继续阅读

- 先读论文图 2 对照 §III 的三个证据协议，再读表 IV–V 核对不同分母为何不能混用。

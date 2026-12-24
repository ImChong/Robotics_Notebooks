---
type: entity
title: "DexWLA：面向智能体灵巧操作的世界语言动作模型 / Dexterous World-Language-Action Model"
project_id: dexwla
arxiv: "2612.35449"
project: https://dexwla.github.io/
tags: [paper, dexterous-manipulation, world-model, tactile, agentic-robotics]
status: complete
updated: 2026-12-23
summary: "Sharpa 与上海交通大学将语言、视觉、触觉和三维预测作为动作学习监督，用分层智能体与快速反应式灵巧策略形成闭环。"
sources:
  - ../../sources/papers/dexwla-arxiv-2612-35449.md
  - ../../sources/sites/dexwla-project.md
original:
  - ../../sources/papers/dexwla-arxiv-2612-35449.md
  - ../../sources/sites/dexwla-project.md
related:
  - ./paper-momainf.md
  - ./sharpa-robotics.md
  - ../concepts/world-action-models.md
  - ../concepts/contact-rich-manipulation.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
---

# DexWLA：面向智能体灵巧操作的世界语言动作模型

[论文原文](https://arxiv.org/abs/2612.35449) · [全文 HTML](https://arxiv.org/html/2612.35449v1) · [项目主页（Coming soon）](https://dexwla.github.io/)

## 一句话定义

DexWLA 将通用 VLM 的任务分解与快速视觉触觉动作生成解耦，训练时引入未来视觉、语言、接触和三维表征监督，执行时仅生成动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| WLA | World-Language-Action | 世界、语言与动作联合学习 |
| VLM | Vision-Language Model | 视觉语言模型 |
| SALA | Semantically Aligned Latent Actions | 语义对齐潜动作 |
| SME | Streaming Memory Encoder | 流式历史视觉编码器 |
| RTC | Real-Time Chunking | 实时动作块衔接 |

## 为什么重要

相比让大语言模型逐步直接控制关节，将语义决策与接触反馈分层降低了推理延迟与低层动态交互的耦合。人类视频的手指协同先验也比平行夹爪更适合多指手迁移。

## 核心机制

| 字段 | 内容 |
|---|---|
| 研究机构 | Sharpa Robotics、上海交通大学（Shanghai Jiao Tong University） |
| 版本 | arXiv v1，2026-12-21 投稿；报告封面 12-22 |
| 本体 | Sharpa North：双 7 DoF 臂、双 22 DoF W01 手，每指光学触觉 |
| 代码 / 权重 | 主页仅预告，未核实公开实现、模型检查点或完整训练数据 |

- 数据：约 32,000 小时人类第一视角视频、2,800 小时跨本体轨迹、2,400 小时 Sharpa 视触觉示范是原始规模；筛选后预训练 28,687 小时，加增广 3,440 小时为 32,127 小时；中训练 1,033 小时实录 + 1,475 小时增广。采样比例从机器人 10% 增至 75%，不等于原始小时占比。逐手、逐通道、逐时间 mask 处理缺失标签，依据有效动作窗口质量及场景/任务稀缺程度采样。
- Qwen3-VL-4B 主干接受三路图像、历史视觉、指令和视觉目标提示；0.60B Action Expert（36 层）联合注意力融合本体状态、20 个当前接触 token、预测查询。SALA 对齐人和机器人潜动作；训练用 Image Expert / Contact Expert / 3D Tokenizer 等提供未来目标，部署移除辅助头/教师，保留当前 Contact Encoder、SME 和查询。
- 上层 harness 支持语音打断、快速/大模型路由和 critic；后者观察任务是否完成，可改语言或图像标框并重新执行，不更新动作策略权重。

### 流程总览

```mermaid
flowchart LR
  U["语言 / 目标图框"] --> H["Harness + VLM / critic"]
  H --> P["Qwen3-VL + 0.60B Action Expert"]
  V["RGB / 触觉 / 本体 / 历史"] --> P
  D["训练期未来视觉 / 语言 / 接触 / 3D"] -.监督.-> P
  P --> A["动作块"]
  A --> R["机器人执行"]
  R --> V
  R --> H
```

### 动作与观测接口（附录 C）

| 索引（左闭右开） | 含义 |
|---|---|
| 0:7 / 54:61 | 左/右臂 7 轴 |
| 7:16 / 61:70 | 左/右腕 xyz 与 rot6d |
| 16:17 / 70:71 | 左/右夹爪开合绝对量 [0,1] |
| 17:39 / 71:93 | 左/右 22 手指关节 |
| 39:54 / 93:108 | 左/右五指尖 xyz（掌系） |
| 108:115 | 躯干、颈部七维（两维无监督） |
| 115:120 | 保留 |

120 维统一动作张量的缺失通道按本体监督 mask 填充；状态为绝对值，未来动作相对当前观察锚点，夹爪除外。64 步、60 Hz 轨迹约 1.07 s，不等于 25 Hz 策略推理。SME 历史最长约 16 s；推理按动作块缓存前缀及 133 个上下文 token，10 步 Euler 仅更新 64 个动作 token。附录 B 的 4090 单 batch、BF16、10 步从三张 JPEG 到 CPU 收到动作块中位 41 ms，测试未包括 SME 和 Contact Encoder，不是全链路测量。

## 评测与指标

| 评测 | 作者结果及条件 |
|---|---|
| 人类视频扩展 | RoboCasa-DC 同下游监督：32k 小时对 GR-1 提升 12.1 个百分点、Panda 提升 5.1 个百分点，增益比约 2.4，而非成功率 2.4 倍 |
| Bench2Dex | vision-only 单任务微调 3542/5200=68.12%，Score 77.34；四种扰动各 50 回合 |
| RoboCasa-GR1 / DexJoCo | 单多任务微调策略分别 85.08%（24×50）和 83.94%（1385/1650，3 seed） |
| North 零样本 | 65/100（10 任务每任务 10 次），抽纸仅 1/10、放抽屉 2/10 |
| 记忆 / 长时程 | 积木重排 19/20；工具箱 27/50 交接、18/50 放置（10 回合×5 工具，不是整回合成功率） |
| 盲抓 | 97/100 首抓并正确识别，75/100 最终取出；RGB 为固定零图，仍输入触觉和本体，额外 MLP |
| 交互与恢复 | 448 次语音回放，结束至意图判定平均 146.6 ms，停止/暂停 160.1 ms；手掌反向到腕位移达 3 mm 且保持 0.1 s 的中位 1.08 s；仿真拼图 116/126 对 70/126 |

## 与基线模型对比

| 评测 | 作者结果及条件 |
|---|---|
| MoMaInf Kitchen10 | 595/1000（59.5%），300 示范/任务、30k 步、固定底座；SageVLA-A2 54.9% |
| 六真机接触任务 | 83/120（69.17%），每任务各模型用同一划分单任务微调；π0.5 50.83%，GR00T N1.7 47.50%；USB/Type-C 插入仅 35%/30% |

## 工程实践

区分观测采集、动作块生成、物理指令执行、外层 critic、真正停止执行的时间戳；语音识别响应只能衡量意图判定。用 [MoMaInf](./paper-momainf.md) 的固定初态、受信评分器及统一日志对齐评测，比较仿真与实际执行必须各自报告。

### 源码运行时序图

**不适用**：官方主页只显示 Coming soon，没有可核实的部署入口、训练代码、权重及完整数据；上图依据报告而非源码。

## 局限与风险

训练和评测由作者报告；视觉/触觉具体归一化的运行实现未发布，部署复现尚不可验证。所谓跨本体仿真 benchmark 采用项目专门微调或任务微调，不应误读为未见机器人零样本。拼图为仿真。25 Hz 策略刷新不证明所有软硬件环节的最坏延迟或紧急停止能力。

## 结论

DexWLA 的关键是将学习的多模态物理先验压缩至可实时运行的动作策略，并通过上层提示与独立评估器进行恢复。现阶段优先看架构和评测协议，等待可验证的实现发布。

## 关联页面

- [Project MoMaInf](./paper-momainf.md)
- [Sharpa Robotics](./sharpa-robotics.md)
- [世界动作模型](../concepts/world-action-models.md)
- [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [模仿学习](../methods/imitation-learning.md)
- [操作任务](../tasks/manipulation.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 参考来源

- [论文归档：全文及 A–H 附录](../../sources/papers/dexwla-arxiv-2612-35449.md)
- [项目页归档](../../sources/sites/dexwla-project.md)

## 推荐继续阅读

- [论文附录 C：模型与动作接口](https://arxiv.org/html/2612.35449v1)
- [MoMaInf 技术报告](https://arxiv.org/abs/2612.35350)

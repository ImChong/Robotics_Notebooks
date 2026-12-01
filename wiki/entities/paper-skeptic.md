---
type: entity
project_id: skeptic
tags: [paper, agentic-manipulation, skill-library, failure-diagnosis, scnu]
status: complete
updated: 2026-12-01
arxiv: "2611.33560"
project: https://wenfangsun.cn/Skeptic/
code: https://github.com/lmsdss/Skeptic
original:
  - ../../sources/papers/skeptic_arxiv_2611_33560.md
related:
  - ../methods/aspire.md
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/skeptic_arxiv_2611_33560.md
  - ../../sources/sites/skeptic.md
  - ../../sources/repos/skeptic.md
summary: "不更新模型权重，改用带观测来源的执行日志指导程序修复，并以源程序实测表现和独立复现作为技能入库双门槛。"
---

# Skeptic：基于执行证据诊断失败并发现机器人技能

*Skeptic: Grounding Failure Diagnosis for Robot Skill Discovery*

## 一句话定义

不更新模型权重，改用带观测来源的执行日志指导程序修复，并以源程序实测表现和独立复现作为技能入库双门槛。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 冻结权重的程序编写智能体 |
| API | Application Programming Interface | 动作调用的返回值不等于任务完成 |
| FP8 | 8-bit Floating Point | 论文主实验的推理精度 |

## 为什么重要

夹爪 API 的成功回报可能只是动作执行完成，不能证明拿住了物体。把一次失败写成「任务不可能」既会浪费剩余修订预算，也可能阻碍后续任务发现可用策略。

## 核心信息

| 项目 | 内容 |
|---|---|
| 英文标题 | Skeptic: Grounding Failure Diagnosis for Robot Skill Discovery |
| 机构 | 阿姆斯特丹大学、华南师范大学 |
| 原文 | [arXiv:2611.33560 v1](https://arxiv.org/abs/2611.33560) / [PDF](https://arxiv.org/pdf/2611.33560v1) |
| 首次提交 | 2026-11-25 |

## 核心原理

1. **执行事件与物体终态（§3.2）：** 失败开发运行的动作返回、本体读数和深度关键帧按调用对齐；保留夹爪开度、目标余差、接触区域可见表面和已分割物体终态。读数、视觉观察和推断分别标记。
2. **修复与技能入库（§3.3）：** 协调器调度编程 worker 和独立 verifier。LIBERO-Pro 中源程序需在 15 个开发种子通过至少 8 个，且 verifier 独立复现获 sound；外部守护进程复核并提交只读技能库。
3. **对照与失效（§4、附录 E–H）：** 冻结 Qwen3.8-27B，保持程序修订预算、初始库和接口相同；两次主实验中 LIBERO-Pro 80 任务留出成功率 63.4%→78.3%，Robosuite 7 任务 35.3%→47.0%。真实操作和模型迁移未验证。

## 流程总览

```mermaid
flowchart TD
  A["任务指令 + 只读技能库"] --> B["Worker 编写或修改程序"]
  B --> C["仿真执行：原语、本体读数和深度"]
  C --> D["失败：事件证据与物体终态"]
  D --> B
  C --> E["候选源程序与开发集成功数"]
  E --> G{"通过开发门槛且独立复现？"}
  G -->|是| H["更新技能库供后续任务检索"]
  G -->|否| I["保留记录，不入库"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant S as launch/campaign.sh
  participant W as 协调器与 Worker
  participant H as cap-harness 包装器
  participant V as ASPIRE 仿真服务
  participant L as obs_timeline.py
  participant P as promote.py daemon
  S->>P: 启动独立的技能晋升服务
  S->>W: 开启本地模型驱动的阶段会话
  W->>H: 运行候选机器人程序
  H->>V: 执行并记录开发运行
  V-->>H: 动作与观测记录、开发结果
  H->>L: after-cli 整理失败回合
  L-->>W: 时间线与每个失败种子的摘要
  W->>P: 提交经独立核验的暂存提案
  P->>P: 复算开发成绩、核对哈希版本和 verdict
  P-->>W: 资格通过时更新只读技能库
```

## 实验与评测

| 条件 | ASPIRE → Skeptic | 读数边界 |
|---|---|---|
| LIBERO-Pro 全 80 任务，50 个留出种子/任务 | 63.4% → 78.3% | 两次独立活动取均值；任务配对 bootstrap 的 95% CI 为 +8.4 至 +21.6 个百分点 |
| LIBERO-Pro 前 60 个任务，按活动计 | 错误的不可行判断 19.5 → 8.5 项 | 若任一已报告配置达到 80% 则可反驳；不是物理可行性的完整证明 |
| Robosuite 七任务，100 个留出种子/任务 | 35.3% → 47.0% | 25 个开发种子中至少通过 14 个才能晋升；螺母装配仍为 0% |

## 与其他工作对比

只加晋升门槛会提高重试后的成功率，却不保证首次尝试更好；动作和终态日志直接帮助首轮修复。与 [ASPIRE](../methods/aspire.md) 相比是改协议，不是换更大的基础模型。

## 结论

不更新模型权重，改用带观测来源的执行日志指导程序修复，并以源程序实测表现和独立复现作为技能入库双门槛。

- 先将调用完成、物理效果和任务成功分开记录。
- 把独立复现与源程序开发表现写成两道验收条件。
- 另行评估样本外物体、真实传感噪声和长程接触任务。

## 工程实践

可从官方 LIBERO-Pro preflight 验证失败回合日志与服务；整轮活动依赖固定 ASPIRE v1.0、vLLM、本地模型、感知/规划组件。作者公开配置需要 4 张 94 GB H100 与至少 64 个 CPU 核，零 API 费不等于零算力成本。

## 局限与风险

仅两个仿真基准、主比较只有一个冻结模型；未做真机验证，终态摘要也只覆盖程序已分割物体。公开仓库说明覆盖 LIBERO-Pro 80 任务，未确认 Robosuite 完整复现入口。

## 关联页面

- [ASPIRE（NVIDIA）](../methods/aspire.md)
- [智能体式操作策略](../methods/agentic-manipulation-policies.md)
- [机器人操作](../tasks/manipulation.md)
- [相关纵深路线](../../roadmap/depth-rsi.md)

## 推荐继续阅读

- [官方项目页](https://wenfangsun.cn/Skeptic/)

## 参考来源

- [论文 v1 归档](../../sources/papers/skeptic_arxiv_2611_33560.md)
- [官方项目页归档](../../sources/sites/skeptic.md)
- [官方源码归档](../../sources/repos/skeptic.md)

---
type: entity
tags:
  - paper
  - code-as-policy
  - vla
  - manipulation
  - local-llm
status: complete
updated: 2027-01-02
arxiv: "2609.26499"
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../entities/paper-pai-2209-07753-codeaspolicies.md
  - ./paper-industrialvla-bench.md
  - ./paper-embodiedswe.md
  - ../overview/collab-wm-12-papers-technology-map.md
sources:
  - ../../sources/papers/agentic-coding-manipulation_arxiv_2609_26499.md
  - ../../sources/sites/agentic-coding-manipulation.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md
original: ../../sources/papers/agentic-coding-manipulation_arxiv_2609_26499.md
summary: "Agentic Coding Agent（arXiv:2609.26499）：本地 Qwen3.8-27B + coding-agent harness 控制 UR3e，自行编写/调试代码；9 玩具任务 45 次试验完成 30 次泛化。"
authors:
  - "Raman Talwar"
  - "Elias Nijs"
  - "Andreas Verleysen"
  - "Francis wyffels"
---

# Agentic Coding Agent（arXiv:2609.26499）

**Agentic Coding Agent**（*Generalizing Manipulation Skills with a Local Coding Agent*，[arXiv:2609.26499](https://arxiv.org/abs/2609.26499)，[项目页](https://rtalwar2.github.io/agentic-coding-for-robot-manipulation/)）来自 [具身智能小站 12 篇盘点](../../sources/blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md)。

> 署名核对（2027-01-02）：[arXiv:2609.26499v1 作者元数据](https://arxiv.org/abs/2609.26499v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**本地 Qwen3.8-27B + coding-agent harness 控制 UR3e，自行编写/调试代码；9 玩具任务 45 次试验完成 30 次泛化。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉–语言模型 |
| SDK | Software Development Kit | 机器人控制软件开发包 |
| TCP | Tool Center Point | 工具中心点 |
| HSV | Hue Saturation Value | 颜色空间阈值分割 |

## 为什么重要

- 固定动作接口或训练策略换任务成本高；探本地 VLM 能否用已文档化 procedure 泛化到新颜色/尺寸/组合。
- 开源结论：**未开源**（步骤 2.5，2026-09-23）。
- 与 [12 篇技术地图](../overview/collab-wm-12-papers-technology-map.md) 中同类工作可横向对照。

## 流程总览

```mermaid
flowchart TD
    A["Agent setup（每台机器人配置一次）<br/>本地部署的语言模型 + 系统提示 + 工具 + Skills + workspace 模板"] --> B["每个 session：隔离 workspace（模板全新复制）<br/>含平台手册 Manual"]
    S["Skills：按物体的步骤化流程文档<br/>仅名称与一行描述在 prompt，相关时才载入正文"] --> B
    B --> C["模型推理<br/>measure-act-verify 循环"]
    C --> D["直接调用 9 个平台操作之一<br/>结果直接回到上下文"]
    C --> E["读写并运行脚本<br/>经 SDK 批量调用同样的操作"]
    D --> F["Platform：单一 HTTP 服务，独占硬件"]
    E --> F
    F --> G["安全限制：笛卡尔目标夹入工作空间盒<br/>线速度/关节速度/夹爪力上限，启动即 motion lock"]
    G --> H["机械臂执行<br/>look / get_state / locate_* / descend_to_contact 反馈回模型"]
    H --> C
```

图依据：论文 §III-A/B（Fig. 2、TABLE I–II）

## 核心原理

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.26499](https://arxiv.org/abs/2609.26499) |
| **开源** | **未开源** |
| **要点** | Platform HTTP 服务（9 个运动/感知原语 + 安全包络）+ Skills 文档 + agent workspace 写脚本执行。 |
| **文内指标** | 15.8h 机器人时间；成功复做后时长与 token 约减半；平台/agent 代码明确不发布。 |

## 源码运行时序图

**不适用**（入库日模型/训练权重未公开，或仅有 API/CLI 封装；无可运行官方训练/推理入口。）

## 工程实践

- Platform HTTP 服务提供 9 个运动/感知原语及安全包络（工作空间盒 + 速度/力上限），agent 在隔离 workspace 中调用 SDK 编写并调试执行脚本；目前平台与 agent 代码未开源。

## 局限与风险

- 视觉感知误读与缺乏机器人本体（body schema）模型是主要失败来源；局部 coding-agent 依赖预写 Manual 与 Skills 文档覆盖度。

## 实验与评测

- 15.8h 机器人时间；成功复做后时长与 token 约减半；平台/agent 代码明确不发布。
- **读法：** 索引级摘要；逐项对照与 baseline 以原文 PDF 为准。

## 与其他工作对比

- 横向索引见 [12 篇技术地图](../overview/collab-wm-12-papers-technology-map.md)；与同 arXiv 节点不重复造页。
- [EmbodiedSWE](./paper-embodiedswe.md) 将 coding agent 的可验证仿真解扩增为 VLA 示范，形成从任务程序到策略训练数据的另一条路线。

## 结论

**Agentic coding 证明 procedure+skills 可泛化，但感知误读与无 body schema 是主要失败源；非开箱部署方案。**

1. 开源边界：**未开源** — 以项目页实际链接为准（入库日 2026-09-23）。
2. 核心机制：Platform HTTP 服务（9 个运动/感知原语 + 安全包络）+ Skills 文档 + agent workspace 写脚本执行。…
3. 部署前核对任务协议与硬件条件，勿直接横比公众号摘录数字。

## 关联页面

- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [paper-pai-2209-07753-codeaspolicies](../entities/paper-pai-2209-07753-codeaspolicies.md)
- [paper-industrialvla-bench](./paper-industrialvla-bench.md)

## 参考来源

- [agentic-coding-manipulation_arxiv_2609_26499.md](../../sources/papers/agentic-coding-manipulation_arxiv_2609_26499.md)
- [wechat_embodied_station_12_papers_collab_wm_2026-09-23.md](../../sources/blogs/wechat_embodied_station_12_papers_collab_wm_2026-09-23.md)
- [arXiv:2609.26499](https://arxiv.org/abs/2609.26499)
- [arXiv PDF](https://arxiv.org/pdf/2609.26499)：已通读方法部分（实验与附录以略读为准）：§III Method（A Platform layer、B Agent setup）、§IV-D

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.26499)
- [项目页](https://rtalwar2.github.io/agentic-coding-for-robot-manipulation/)


---
type: entity
project_id: anthropic-fde-agent-playbook
project: https://claude.com/resources/articles/how-anthropics-engineers-turn-ideas-into-ai-agents
tags: [anthropic, llm-agents, software-engineering, evaluation, deployment]
status: complete
updated: 2026-12-08
summary: "Anthropic FDE 的企业智能体交付手册：先筛选用例与就绪条件，再约定验收、迭代评测、影子运行、签署上线和持续维护。"
original: ../../sources/blogs/anthropic_fde_agent_playbook_2026_12_07.md
sources:
  - ../../sources/blogs/anthropic_fde_agent_playbook_2026_12_07.md
related:
  - ../concepts/ai-agent-evaluation.md
  - ../concepts/behavior-and-acceptance-driven-development.md
---

# Anthropic 工程师如何把点子做成 AI 智能体 | How Anthropic's engineers turn ideas into AI agents

## 一句话定义

Abby Sticha 与 Anthropic FDE 团队分享的企业交付手册，用五个阶段、十三个步骤，把「原型能跑」推进到「业务、风控和运维都能据证据决定是否上线」。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| FDE | Forward Deployed Engineering | 与客户一起建设并交付系统的工程团队 |
| ARD | Agent Requirement Document | 记录现状、边界、验收和责任的智能体需求文档 |
| SME | Subject Matter Expert | 审阅业务结果、解释边界案例的领域专家 |
| DRI | Directly Responsible Individual | 有权处理争议、对决定负责的人 |
| SOP | Standard Operating Procedure | 记录常规操作及决策规则的标准规程 |
| MCP | Model Context Protocol | 在文中用于组织智能体连接业务系统的工具接口 |

## 为什么重要

作者观察到，构建原型往往没有环境、数据权限、专家审阅和签署上线耗时。先厘清哪些事情值得让模型判断，再把可读、可写、必须交给人以及不可接受的错误写成明确约定，比做完演示后才让审批方看结果更能暴露交付阻塞。

## 核心原理：五阶段与十三步

| 阶段 | 步骤 | 核心产物或退出条件 |
|---|---|---|
| 优先排序 | 01 筛选用例 | 分开判断技术与商业适合度、组织与环境就绪度。确定性逻辑优先用代码；适合但没准备好的用例暂缓。 |
| 调研与设计 | 02 观察原流程；03 设计智能体架构；04 设计平台；05 设计验收条件 | 基线与 ARD、目标流程中的人机分工、按任务组织的 MCP 工具和隔离运行环境；签批人书面同意质量指标、严重错误、权限和人工复核。 |
| 构建与验证 | 06 做原型；07 建评测；08 按评测迭代；09 搭生产环境；10 生产影子运行 | 用生产快照与匹配接口的模拟 MCP 做可重复评测；将生产环境冒烟测试与实时只观察的影子运行区分开。 |
| 上线决策 | 11 确认上线签署 | 将生产证据对照约定标准，记录上线或暂缓，由业务发起人和所需治理责任人签署。 |
| 持续运营 | 12 规划渐进放量；13 运维 | 按风险调整人工抽查，预设回滚条件，明确所有人；变更跑回归，监控漂移和单案成本，保持 SOP 与智能体指导同步。 |

下图是对原文交付流程的归纳，不是源码运行时序。

```mermaid
flowchart TD
    A["评估候选用例"] --> B{"适用且就绪？"}
    B -->|否| C["延后、转向其他方案或保留在需求池"]
    B -->|是| D["调研流程，设计权限与书面验收"]
    D --> E["做原型，冻结黄金评测集"]
    E --> F["运行评测，聚类失败，修补并复测"]
    F --> G["接入生产环境，做冒烟与影子验证"]
    G -->|新失败纳入下一版评测| F
    G --> H{"证据满足验收并获签署？"}
    H -->|否| F
    H -->|是| I["分批上线，监控、回归与回滚"]
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

- **先把验收写进设计。** 对照现行流程和新流程，确认业务基线、异常分流、人工审核点、写权限及最后决策人。允许用早期实验校准目标，进入生产测试前锁定。
- **把训练式迭代和发版验证分开。** 冻结并版本化快照与黄金集，保留输入本来的杂乱度及专家判定理由；可机械判定的用代码，主观项用专家制定的评分规则并抽查。每轮回看完整轨迹、聚类失败、调整提示词/技能/工具后重跑，不在留出集上调参。
- **影子运行不把输出施加到业务。** 在实时案例中让新老流程并行，由专家按同一规则评分，同时看成本、延迟和集成故障。找到的新错误进入后续评测版本，而非悄悄改掉当前比较基线。
- **机器人研发借鉴（非原文实验）：** 可把人工接管回放、隔离环境下的影子执行、正式执行授权分别记录。业务影子运行不能替代真机隔离、安全联锁或硬件验收。

## 局限

这是特定 FDE 团队总结的交付方法，不提供受控实验、统一准确率、可外推的上线周期或具体客户工程。文章引用的 SDK、托管运行时和外部指南不等于公开了这套交付的参考实现，故不绘制源码运行时序图。黄金集达标、影子试运行和正式审批是不同的证据层次，均不能替代上线后持续监测。

## 关联页面

- [AI Agent 评测](../concepts/ai-agent-evaluation.md)：补充 grader、环境终态、留出与回归评测。
- [行为驱动与验收测试驱动开发](../concepts/behavior-and-acceptance-driven-development.md)：补充让业务、技术与验收方提前对齐可观察行为的通用方法。
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：把调研阶段约定的读写权限、结果和失败语义落实成可检查的工具契约。
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)：对照原文第 07–08 步，记录可复现的评测证据，按失败类型迭代后复测。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：用于机器人场景的延伸阅读；企业软件验收不能替代物理任务和真机安全评测。

## 参考来源

- [Anthropic 官方全文归档](../../sources/blogs/anthropic_fde_agent_playbook_2026_12_07.md)。

## 推荐继续阅读

- 负责上线前的质量验证：先读原文第 05、07–10 步，再到 [AI Agent 评测](../concepts/ai-agent-evaluation.md)。
- 要设计接管和风险验收：先把关键错误、触发事件和人工动作写成可观察例子，再对照 [行为驱动与验收测试驱动开发](../concepts/behavior-and-acceptance-driven-development.md)。

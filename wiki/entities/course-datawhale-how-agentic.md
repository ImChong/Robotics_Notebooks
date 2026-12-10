---
type: entity
project_id: datawhale-how-agentic
project: https://datawhalechina.github.io/how-agentic/
code: https://github.com/datawhalechina/how-agentic
tags: [course, datawhale, agent, vla, simulation]
status: complete
updated: 2026-12-08
summary: "Datawhale 的智能体设计手册：从旅行助手的运行循环到六个专题；具身章节以 SmolVLA 双臂装盘串起示范检查、微调和闭环评估。"
original: ../../sources/courses/datawhale-how-agentic.md
sources:
  - ../../sources/courses/datawhale-how-agentic.md
related:
  - ./hello-agents.md
  - ./paper-smolvla.md
  - ./robotwin.md
  - ../methods/action-chunking.md
  - ../methods/vla.md
---

# How-Agentic: Designing an AI Agent from Scratch / 从零开始设计智能体

## 一句话定义

**How-Agentic** 是 Datawhale 维护的智能体设计手册。上篇用一个旅行助手串起工具执行、上下文、检索和记忆，下篇用六个独立案例讲解如何设计并验证不同类型的智能体系统。

## 英文缩写速查

| 缩写 | 英文全称 | 本课程中的用法 |
| --- | --- | --- |
| MCP | Model Context Protocol | 统一接入外部工具 |
| RAG | Retrieval-Augmented Generation | 检索外部知识并在回答中保留来源 |
| RL | Reinforcement Learning | 用环境反馈更新智能体决策策略 |
| VLA | Vision-Language-Action | 从相机图像、任务指令和机器人状态预测动作 |

## 为什么重要

它把「模型给出了动作」与「环境证实任务完成」拆开。第 9 章的装盘案例让这种分工变得可观察：夹爪合拢不等于食物被抓到，验证损失下降也不等于闭环表现改善。

## 核心原理

- **上篇（1–4 章）**：在同一份旅行助手上逐步加上循环、工具与错误恢复、上下文预算、知识检索及跨会话记忆。
- **下篇（5–10 章）**：可以独立选读记忆、多智能体协作、自进化、Agentic RL、具身智能和执行基础设施。具身专题按接口回放、示范微调、闭环评估推进。
- **装盘例子**：策略看到三路相机画面、任务文本与 14 维机器人状态，每次输出 50 个双臂关节与夹爪目标；默认只执行前 10 个，再观测并预测。任务检查器单独读取模拟物体状态，不把物体真值交给策略。

```mermaid
flowchart TD
    A["旅行助手：工具、上下文、检索和记忆"] --> B["按目标选择六个实践专题"]
    B --> C["具身专题：回放示范，检查观察和动作接口"]
    C --> D["按完整示范划分数据，微调 SmolVLA"]
    D --> E["开发场景选检查点"]
    E --> F["固定最终场景，闭环装盘并检查失败"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as code/chapter01|02/travel_assistant/main.py
    participant H as harness.py + loop.py
    participant M as model_client.py + plan_tools.py
    C->>H: 初始化第 1–2 章旅行助手运行时与实验脚本 `run_experiment.py`
    H->>M: 执行上下文管理、工具可见性与规划循环直到完成或恢复状态
```
上述时序依据 `datawhalechina/how-agentic` 仓库 `code/chapter01/` 与 `code/chapter02/` 示例脚本。

## 工程实践

第 9 章复用 RoboTwin 的 ALOHA AgileX 双臂、食物与示范资源，在 SAPIEN 3.0.3 上搭建独立适配器。每个动作保持 15 个物理步，物理频率 250 Hz；评估上限是 400 个动作。建议先做 9-1 示范回放，确认三路相机和关节／夹爪映射，再做 9-2 训练和 9-3 独立闭环评估。官方教材给出的本地验证组合是 Windows 原生仿真与 WSL2 模型环境；跑示范、跑现成模型和从头配置微调的硬件要求不同。

9-3 的入口 `run.py` 调用 `shared/run_eval_suite.py`；评估套件读固定协议并逐场景启动 `evaluate_closed_loop.py`。模型进程通过本机 HTTP 接收请求。若连接超时，客户端只在收到响应前按原输入重试一次；不以示范动作替代预测。

```mermaid
sequenceDiagram
    participant E as 评估套件与场景进程
    participant S as FoodServingScene
    participant P as 本机 SmolVLA 服务
    E->>P: 检查服务就绪与模型身份
    E->>S: 按固定种子初始化场景
    loop 未完成且未用尽动作预算
        E->>S: 获取三路 RGB 和机器人状态
        E->>P: 提交观察、指令和随机种子
        P-->>E: 返回 50 个动作及检查点身份
        E->>S: 执行前 10 个以内的动作并记录
        S-->>E: 返回掉落与完成标记
    end
    E->>S: 保持末尾目标并复查稳定性
    E->>E: 写入单场景结果与套件汇总
```

作者用 5 个开发场景挑检查点，再对比 20 个未参与选模的仿真场景。相同控制与归一化设置下，预训练基线完成 0/20，微调模型完成 6/20。8,000 步与 18,000 步的验证损失分别是 0.0127 和 0.0094，但开发场景完成数分别为 3/5 和 1/5，因此选择的是 8,000 步检查点。

## 局限

以上是双臂装盘教学实验，不是 RoboTwin 官方榜单或真机结果，不能推断通用厨房操作能力。开发与最终评估种子分开，但统一数据未暴露完整原始布局标识，不能声称训练与评估布局严格去重。本次核对了源码和发布入口，未下载权重、运行仿真或训练。教材 README 声明 CC BY-NC-SA 4.0；模型和第三方素材须分别核对许可。

## 关联页面

- [Hello-Agents](./hello-agents.md)：同一维护社区的前序入门课程，定位不同。
- [SmolVLA](./paper-smolvla.md)：第 9 章采用的预训练模型。
- [RoboTwin](./robotwin.md)：装盘场景和示范资源的上游。
- [动作分块](../methods/action-chunking.md)：预测一个动作块，却只执行其前缀的控制设计。
- [视觉语言动作模型](../methods/vla.md)：对比从目标语言到关节目标的策略接口。

## 参考来源

- [课程原文与固定版本记录](../../sources/courses/datawhale-how-agentic.md)
- [课程官方仓库](https://github.com/datawhalechina/how-agentic)

## 继续阅读

- [中文教材](https://datawhalechina.github.io/how-agentic/zh/)
- [第 9 章实验与证据](https://github.com/datawhalechina/how-agentic/tree/ffd795a82fe5a16257c29c9481808e1181996b11/code/chapter09)

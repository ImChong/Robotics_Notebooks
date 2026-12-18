---
type: entity
tags: [robot-use-agent, agentic-robotics, manipulation]
status: complete
updated: 2026-12-18
project_id: skydive-rua-roboparty
project: https://github.com/Roboparty/skydive-RUA
original: ../../sources/repos/skydive-rua-roboparty-2026-12-18.md
sources:
  - ../../sources/repos/skydive-rua-roboparty-2026-12-18.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ../concepts/robot-use-agent.md
  - ./article-robotshub-skydive-robot-harness.md
  - ./skyrua-hexafuture.md
summary: "RoboParty 的 skydive-RUA 用不断步进的 RoboDojo 抓取评测来区分模型决策耗时、画面到执行延迟和实际抬升结果。"
---

# skydive-RUA by RoboParty（不停步仿真中的抓取对照）

## 一句话定义

RoboParty 的 skydive-RUA 用不断步进的 RoboDojo 抓取评测来区分模型决策耗时、画面到执行延迟和实际抬升结果。

## 英文缩写速查

- **RUA (Robot-Use Agent)**：根据任务和反馈选择怎样调用机器人的能力。
- **API (Application Programming Interface)**：用来提交请求和读取设备或仿真反馈的接口。

## 为什么重要

如果推理时物理世界继续变化，模型答得快并不意味着动作能基于新鲜观测及时生效。

## 核心机制

六个布局在四个模型/接口组合各运行一次。控制步长 40 ms，图像每四步更新；模型给出局部动作选项，执行器处理逆运动学和插值。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant S as 模拟器
  participant P as RUA Policy
  participant M as 模型接口
  participant V as 独立评分
  S->>P: 更新画面和本体状态
  P->>M: 请求决策
  Note over S: 等待期间仿真仍步进
  M-->>P: 返回动作选择
  P->>S: 检查并执行动作
  S-->>V: 终局物体状态
```

## 工程实践

逐回合 CSV 中 Skydive JSON 为 2/6、按钮为 1/6，两种 DeepSeek 接口均为 0/6。JSON 决策 P50 为 688 ms（仅有效回复），画面到执行 P50 为 1,272 ms，不是同一段时延。

## 局限

仅一项抓取任务的 24 次仿真试验；提示、传输、渲染和异常处理不同，不能从结果单独归因动作格式，也没有官方榜单得分或真机验证。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [Robot-Use Agent](../concepts/robot-use-agent.md)

## 参考来源

- [原始资料归档](../../sources/repos/skydive-rua-roboparty-2026-12-18.md)

## 推荐继续阅读

- [OpenRUA](./paper-openrua.md)
- [Auriga](./paper-auriga-technical-report.md)
- [OpenSauce](./paper-opensauce.md)

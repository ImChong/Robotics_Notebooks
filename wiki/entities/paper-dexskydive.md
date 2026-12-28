---
type: entity
project_id: paper-dexskydive
project: https://gulucaptain.github.io/DexSkydive/
code: https://github.com/gulucaptain/DexSkydive
arxiv: "2612.30130"
status: complete
updated: 2026-12-26
tags: [nus, paper, dexterous-manipulation, robot-use-agent]
summary: "DexSkydive 用曲线表达多关节姿态，将低频语义指令与 50 Hz 局部接触修正分离，实现仿真 WUJI Hand 2 转笔。"
original: ../../sources/papers/paper-dexskydive-2026-12-26.md
sources:
  - ../../sources/papers/paper-dexskydive-2026-12-26.md
  - ../../sources/repos/paper-dexskydive-2026-12-26.md
related:
  - ../tasks/manipulation.md
  - ./openai-skydive.md
  - ../methods/robot-agent-harness.md
  - ./cn-os-wuji-mjlab.md
  - ../concepts/control-inference-frequency-decoupling.md
---

# DexSkydive：通过曲线动态模型控制灵巧手

## 一句话定义

DexSkydive 用曲线表达多关节姿态，将低频语义指令与 50 Hz 局部接触修正分离，实现仿真 WUJI Hand 2 转笔。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CDM | Curve Dynamics Model | 曲线动态模型 |
| GUI | Graphical User Interface | 多关节曲线界面 |
| RMSE | Root Mean Square Error | 均方根误差 |
| MLP | Multi-Layer Perceptron | 多层感知机 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 新加坡国立大学（NUS） |

## 为什么重要

一个桌面鼠标笔画比 20 ms 接触控制慢约43个控制步；让智能体设置意图，让执行器本地处理反馈而非等下一次 GUI 操作。

## 核心原理

语义编码得到动作类、速度、姿态偏移等；以片段ID/相位为条件的神经运动场连续生成参考曲线，残差策略读取当前手与笔状态并修正参考。安全切换图约束何时换动作，影子仿真和 watchdog 检查将来是否掉笔。风险与未来参考曲线呈现在屏幕上。

## 流程总览

```mermaid
flowchart TD
  A["语义指令"] --> B["文本编码器"]
  B --> C["CDM 运动场和切换图"]
  C --> D["参考曲线"]
  D --> E["冻结残差策略"]
  E --> F["MuJoCo 手与笔状态"]
  F --> E
  F --> G["风险头与影子仿真"]
  G --> C
  C --> H["GUI 预览"]
  H --> A
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant W as Browser GUI
  participant T as textmodel.predict
  participant G as generator_core
  participant C as controller_core
  participant S as sim_worker
  participant X as shadow_worker
  W->>T: 语义命令
  T->>G: 参数变更
  loop 20 ms 控制步
  G->>C: 参考曲线
  C->>S: 残差修正后的目标
  S-->>C: 手和笔状态
  end
  G->>X: 切换预演
  X-->>G: 候选结果
  G-->>W: 曲线预览
```

## 工程实践与评测对比

| 指标 | 作者报告（仿真） |
|---|---:|
| 直接画 vs CDM 转笔 | 0/20 vs 20/20 |
| 随机语义指令40 s 持笔 | 36/40 |
| M4 Pro 前台网页控制 | 中位50 Hz，p5 47.9 Hz |
| CDM 指令至曲线变更 | 2.5–25 ms；换类0.3–4.6s |

项目页可运行浏览器 demo，代码和子模型权重公开。预览不是未来接触的精确预测；浏览器后台节流会影响时钟。

## 结论

**把较慢的意图和高速反馈分开，是本研究真正收益。**

1. 用语义参数控制时变参考，而非逐帧操作关节。
2. 验收频率之外再检查换类等待时间和反馈状态年龄。
3. 将仿真转笔成功与真实触觉反馈、硬件适配分开。

## 局限与风险

仅仿真，实体 Wuji 2026-12-26 未验证。影子仿真不能直接替代硬件真实接触；风险头 AUC 0.868，提前掉笔样本仅0.7%。未运行浏览器或模型。

## 关联页面

- [DexSkydive H2 双 Sharpa 仿真驾驶舱](project-dex-skydive-h2.md)：wxx7777 的独立软件项目，与 gulucaptain 的 WUJI 转笔论文并非同一成果。

- [机器人操作](../tasks/manipulation.md)

- [OpenAI Skydive](./openai-skydive.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [Wuji mjlab](./cn-os-wuji-mjlab.md)
- [控制与推理频率解耦](../concepts/control-inference-frequency-decoupling.md)

## 参考来源

- [原始资料归档](../../sources/papers/paper-dexskydive-2026-12-26.md)
- [官方源码核验](../../sources/repos/paper-dexskydive-2026-12-26.md)

## 推荐继续阅读

- [官方入口](https://gulucaptain.github.io/DexSkydive/)

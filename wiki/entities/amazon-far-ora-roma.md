---
type: entity
project_id: amazon-far-ora-roma
project: https://ora-omni.github.io/
code: https://github.com/amazon-far/Ora
repository_owner: amazon-far
tags: [repo, robot-policy, bimanual-manipulation, action-token, long-context]
status: complete
updated: 2026-12-17
original:
  - ../../sources/sites/amazon-far-ora.md
  - ../../sources/repos/amazon-far-ora-roma.md
sources:
  - ../../sources/sites/amazon-far-ora.md
  - ../../sources/repos/amazon-far-ora-roma.md
related:
  - ../methods/robot-policy-learning.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-roma-vlm-policy.md
summary: "Amazon FAR 的 Ora 是 9B ROMA 模型，用同一条长上下文自回归序列交替产生视觉语言推理和机器人动作 token。"
---

# Amazon FAR Ora：实时长上下文机器人动作模型 | Real-Time, Long-Context Robot Intelligence

## 一句话定义

Ora 是 Amazon Frontier AI & Robotics 的 9B Realtime Omni Action Model（ROMA）。它在同一模型序列里交替做视觉语言推理和动作预测，不是南洋理工大学的 RoMA-27B，也不是以脚本工具调用为接口的 ORA 框架。

## 英文缩写速查

- **ROMA**（Realtime Omni Action Model）：实时全模态动作模型。
- **ABC**（仓库中的仿真任务套件）：公开仿真评测入口；按任务及种子汇总，不能与真机对照合并。

## 为什么重要

语言推理有用，但如果每一步都必须等模型把解释说完，双臂就会走走停停。Ora 让推理与动作共享上下文，并在部署端把下一块的生成与当前动作执行重叠。

## 核心机制

模型根据相机、机器人状态和语言指令持续更新上下文，交替产生推理文本与原生动作 token。部署端把生成的动作解码、排队并在本地控制时钟上执行。异步工位可在动作块起始处抓取下一次观测；仿真默认的 lockstep 允许物理时钟等模型，两种设置的时延不可直接比较。

```mermaid
flowchart LR
    A["相机、本体与用户指令"] --> B["长上下文自回归模型"]
    B --> C["推理文本与动作 token 交替输出"]
    C --> D["解码动作块并排队"]
    D --> E["双臂执行与观测采样"]
    E --> A
```

## 官方技术说明：模型每次读什么、输出什么

- 每个约 167 ms 的决策周期（约 6 Hz）读取三路相机、20 维本体观测与新指令。首个输出 token 决定开始文本推理、生成动作块或结束回合。
- 一个动作块用五个离散 token 表示，冻结的 12.6M 参数 FSQ 解码器联合还原五步双臂动作；每步共 20 个连续量（每臂相对平移 3、旋转表示 6、夹爪 1）。观测时刻为 t，动作块瞄准 30 Hz 时序的 t+5 至 t+9；块内各步都以 t 时刻实测末端位姿为锚点。**动作 token 不是逐关节角，也不是一个 token 对应一帧动作。**
- 例行观测及动作从全注意力 KV 缓存淘汰，指令、纠正和推理轮次及其触发观测则保留；Gated DeltaNet 的循环状态仍经过所有轮次。百万 token 指整个回合流，不表示百万 token 都同时保留在全注意力 KV 中。

## 实验与评测

- 官网同初态对照：29 项 ABC 仿真、每项 20 个固定起点，强化学习前后 **263/580（45.3%）→421/580（72.6%）**；104 项仿真总体是 20.2%→46.3%。另报 FP8 400/580（69.0%），不可与主结果混用，也不是室外或真机成功率。
- 单请求延迟图：NVIDIA B200、TensorRT-LLM BF16 + DFlash2，五 token 动作块中位数 **58.6 ms**（72 次，包含观测预填充），中途推理文本的解码中位数 **78.8 ms**（54 次，预填充后开始计时）。两者统计区间不同，不是电机端到端延迟。
- 终点奖励要求一直保持目标到回合结束；作者观察到强化学习后模型倾向保持不动而非主动结束。任务验收应另计停止可靠性与过期动作。

## 工程实践

官方 README 报告上下文 100 万 token（约 5–10 分钟连续交互），双臂动作在 167 ms 步进预算的设置下按 30 Hz 执行。30 Hz 是动作发布／播放的节拍，不等于每秒 30 次完整模型推理；验收还需观察延迟分位数、掉块、过期观测和停止行为。仓库提供 ABC 无界面评测、仿真 playground 和 YAM 双臂部署入口；默认示例可在种子固定的仿真试验先测。公开配方指定 Hopper／Blackwell 等硬件，不能据此宣称消费卡可达到同一频率。

### 源码运行时序

固定提交下核查 `ora/playground/server.py` 的观测、路由和动作块接收，以及 `ora/playground/station_server.py` 的队列和回传路径。以下是启用流水线的工位，不是默认 lockstep 时序。

```mermaid
sequenceDiagram
    participant P as Playground Pilot
    participant M as 流式模型服务
    participant S as StationServer
    P->>S: 请求拍摄和本体状态
    S-->>P: 返回相机帧与状态
    P->>M: 发送带序号的 observation
    M-->>P: route 与匹配当前回合的 action_chunk
    P->>S: execute 提交动作与 pipeline 设置
    S->>S: adapter.submit 排队并开始播放
    S-->>P: 在块开始时回传下一次观测
    P->>M: 动作继续执行时提交新观测
```

### 演示与部署入口不是同一个

[公开 Space](https://huggingface.co/spaces/Amazon-FAR/Ora)是可提交图像或视频来交互的网页演示，不是在浏览器里直接操作真机。YAM 实机与仿真工位分别有[公开部署说明](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/docs)。部署条件与报告中的 30 Hz 播放频率不要混作网页响应速率。

## 与其他工作对比

[南洋理工 RoMA-27B](paper-roma-vlm-policy.md) 后训练于 5,000 个合成环境，输出带标定的操作原语并按轮读取反馈。Amazon Ora 的实机数据、原生动作 token 和连续控制部署是另一条路线，不复用对方成功率或训练配方。

## 局限

项目公开了代码、BF16／FP8／NVFP4 策略权重及 DFlash2 draft 模型，仓库与各检查点发布页按 Apache-2.0 标注。技术报告仍待发布，不能由配置推断完整训练流程或训练数据已发布。本页没有跑推理或真机。

## 关联页面

- [Reflex](./nikitamounier-reflex.md)：独立研究原型及对 Ora 动作压缩与循环记忆的分析，不能将两者视为同一模型或官方复现。

- [FAR-1 Manipulation](amazon-far-1-manipulation.md)：2026-12-16 公告所述的操作头依然走连续 flow；离散动作是后续计划，不能把 FAR-1 的扫码结果归给 Ora。

- [机器人策略学习](../methods/robot-policy-learning.md)
- [双臂操作](../tasks/bimanual-manipulation.md)
- [RoMA-27B](paper-roma-vlm-policy.md)

## 参考来源

- [官方 GitHub](https://github.com/amazon-far/Ora) · [检查点](https://huggingface.co/collections/Amazon-FAR/ora-6b20afcb4bc1fc17457e350c) · [官方演示入口](https://huggingface.co/spaces/Amazon-FAR/Ora)。
- [作者主页正文与评测核查](../../sources/sites/amazon-far-ora.md)。
- [固定快照与核查范围](../../sources/repos/amazon-far-ora-roma.md)。

## 推荐继续阅读

[Ora 官方技术说明](https://ora-omni.github.io/#approach)。先看长任务里什么时候输出推理、什么时候输出动作，再回到代码对照动作块提交与下一帧采样。

先对照官方 playground 的 `lockstep` 与实机时钟，再读 StationServer 的块开始采样、排队和执行完成回传。

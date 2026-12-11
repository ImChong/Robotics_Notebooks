---
type: entity
project_id: duopra
tags: [paper, speech-agent, full-duplex, tool-use, reinforcement-learning, human-robot-interaction]
status: complete
updated: 2026-12-10
arxiv: "2611.25773"
project: "https://cychen2003.github.io/duopra/"
code: "https://github.com/cyChen2003/duopra"
summary: "Duopra 把听说控制、对用户播报和私有工具动作放在同一个流式策略中，区分未发起、发起后未执行、参数错误和任务不完整。"
original: ../../sources/papers/duopra_arxiv_2611_25773.md
sources:
  - ../../sources/papers/duopra_arxiv_2611_25773.md
related:
  - ../methods/humanoid-voice-interaction.md
  - ../methods/agent-tool-use-interface.md
  - ./paper-realtime-venus.md
---

# Duopra：从全双工对话到全双工任务执行（Duopra: From Full-Duplex Conversation to Full-Duplex Agency）

Chiyu Chen、Pengzhou Cheng 等（上海交通大学、腾讯、上海大学、布里斯托大学），[arXiv:2611.25773v1](https://arxiv.org/abs/2611.25773v1)，2026-11-19 提交。

## 一句话定义

Duopra 在听用户说话和播报的同时进行工具决策：前台能直调领域工具，也能把一条完整任务交给后端，但都要保留用户最新的要求并等到实际结果才报完成。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| FDB | Full-Duplex-Bench | v3 测工具任务；v1.0 分开测接话、停顿和打断 |
| SFT | Supervised Fine-Tuning | 教会语音轮次、私有调用与结果回注的协议 |
| LoRA | Low-Rank Adaptation | 第二阶段更新 thinker 的低秩参数 |
| CER / WER | Character / Word Error Rate | 配对回放上的中文字符／英文词错误率 |

## 为什么重要

前台若一直在应答、却没正式发起任务，后端能力再强也帮不上。该工作把发起覆盖率和已执行条件下的成功率拆开，并把用户中途更改参数与多步骤依赖纳入测试。对机器人语音交互，合理的迁移方向是区分口头确认、任务已提交、实际执行成功，而不是把这篇软件基准当作真机控制验证。

## 核心原理

1. 约一秒一个音频单元，thinker 消费新语音及已返回的结构化结果，输出听说控制、公开话语和不会播给用户的私有动作。可见工具分 Direct（领域工具）、Backend（委派入口）和 Both（两者均可见）。委派不是把后端当作能自行补全缺失约束的黑箱：任务请求须包含最新参数、依赖关系和必要的步骤。
2. 训练先用协议 SFT，再用 Dr. GRPO 训练 thinker LoRA。RL 的 2a 先改善调用发起和时机，2b 转向完整执行、参数与相关工作是否完成。仅在仿真工具环境里评估该奖励过程。
3. thinker 更新改变送给 talker 的隐藏状态；第三阶段冻结 thinker 和 talker，只训练中间 projector，使同一公开词元的条件向量接近原模型。该修复不重训工具调用或话轮决策。

```mermaid
flowchart LR
  I["新音频与已返回的工具结果"] --> T["Thinker"]
  T --> C["听和说的控制"]
  T --> V["公开文本与投影后的条件"] --> S["Talker 播报"]
  T --> A["私有动作"]
  A --> D["直调领域工具或委派后端"]
  D --> I
  P["先协议 SFT，再分阶段工具 RL"] -.-> T
  R["冻结两端，只修复语音投影层"] -.-> V
```

## 工程实践

### 公共部署源码

[固定版本](https://github.com/cyChen2003/duopra/tree/331a8904b2dcffda342a586d4d847dd1211c0bdf)包含浏览器音频、WebSocket 服务、CUDA 推理和工具调用支架。以下时序来自 `backend/web/server.py` 的接收、逐单元推理及播放回传，不视为论文 SFT/RL 训练代码：

```mermaid
sequenceDiagram
  participant U as 浏览器
  participant W as WebSocket 会话
  participant M as 音频模型
  participant R as 私有动作路由
  U->>W: 流式 16kHz 单声道输入
  loop 每个音频单元
    W->>M: 音频单元与已完成的结果
    M-->>W: 控制标记、输出音频和词元
    W->>R: 分离并提交私有动作
    R-->>W: 已完成的工具结果供后续单元使用
    W-->>U: 公开音频，或取消已被打断的旧播报
  end
```

把不完整的请求、动作真正执行、最终播报拆成独立日志。为验证中途纠正，可以用录音加模拟工具构造「先说 100，随即改 150」的测试，只接受最终参数；依赖前一步返回的数据必须等结果到齐。对于真实设备或业务副作用，还应在应用侧单独处理权限、幂等与用户确认，而不是从论文的模拟调用正确率推定这些已满足。

本地使用公开仓库的模拟模型输出运行 `tests/test_voice_interrupt.py`，15 项全过，覆盖 WebSocket 会话、打断旧播报和尾部音频处理。这不是实际模型听说能力的验证。

### 源码运行时序图

官方仓库 `cyChen2003/duopra` 提供基准运行与评测脚本 `backend/runtime/deployment_model.py`、`backend/runtime/launch.py` 与 `train/duopra/runtime/engine.py`（检出入口符号 `ReleaseError, Engine, digest`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as backend/runtime/deployment_model.py
    participant HARN as backend/runtime/launch.py
    participant AGT as train/duopra/runtime/engine.py
    participant MET as deployment_model
    RUN->>HARN: Load benchmark manifest and task suite via digest
    HARN->>AGT: Dispatch task observation and query ReleaseError
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 评测与对比

| 对照 | 作者结果 | 适用范围 |
|---|---|---|
| 同用 Qwen3-8B 后端 | 基线 4.7%，Duopra 44.7% | FDB v3 在线流式协议；基线委派 11.0%，实际执行领域工具 10.3%，委派与实际执行不能混算 |
| Duopra 直调工具 | SFT 26.0%，RL1 26.7%，最终 47.7% | 调用覆盖从 44.7% 到 56.3% 再到 81.3%；更多调用不等于更多完整任务 |
| Duopra 经 DeepSeek 委派 | 49.3% | 后端为 DeepSeek-V4.1-Flash；相较同一前台用 Qwen3-8B 的 44.7%，论文未检出显著 Pass@1 提升 |
| FDB v1.0 无工具 | 用户说完 75.6%、实质停顿时误接话 5.4%、接住打断 91.3% | 三项分别报告；这批测试里的自发简短应答并没有保住 |

FDB v3 的 Pass@1 按完整调用匹配判分：参数要对，且不允许漏调或多调。论文用 100 段录音每段 3 个解码种子，共 300 会话/配置，不是 300 位用户，也不是三个独立训练种子。固定后端对照仍包含前端接口差异，只支持对这套流式流水线的结论；与 [Realtime-Venus](./paper-realtime-venus.md) 同属在原基座上叠协议与策略微调的路线。

## 结论

**全双工语音任务代理必须把「口头应答／发起委派」和「按最新参数完成执行并回传结果」分开校验。**

1. **分阶段对齐调用覆盖与参数完整度** — 从 SFT 到两阶段 RL，调用覆盖率升至 81.3% 而直调完整 Pass@1 为 47.7%，高发起率不代表正确完结多步依赖任务。
2. **解耦话音投影修复与策略更新** — 第三阶段仅训练 projector 修复 thinker 改动导致的条件漂移，可在不重训工具调用策略的前提下维持语音播报质量。
3. **仿真基准成绩不替代真机侧安全门禁** — FDB v3 基于预录音频与模拟 API，机器人或真实业务部署仍须在应用侧单独校验权限、幂等与中途改参状态。

## 局限与风险

- FDB v3 用预录音频与模拟 API；不能覆盖用户根据执行结果追加请求的真实闭环。跨系统的公布成绩用不同评委和协议，不是同协议排行榜；论文的单基座与合成语音覆盖也有限。
- 官方提供部署源码与权重入口，未核实完整训练流水线或训练数据已经发布。[GitHub NOTICE](https://github.com/cyChen2003/duopra/blob/331a8904b2dcffda342a586d4d847dd1211c0bdf/NOTICE)不主张整包统一开源授权；Hugging Face 模型卡标注 MIT，但该权重为门控访问，匿名访问文件端点返回 401，不能将模型卡标签当作对代码或第三方组件的授权。
- 未运行 GPU 音频模型、下载权重、访问真实业务工具或复现论文成绩。

## 关联页面

- [人形机器人语音交互](../methods/humanoid-voice-interaction.md)：区分接话控制和实际技能执行。
- [智能体工具使用接口](../methods/agent-tool-use-interface.md)：对齐参数、回传结果和重复调用边界。
- [Realtime-Venus](./paper-realtime-venus.md)：区分在原基座上的协议与策略训练增量。

## 参考来源

- [论文、演示、代码和权重归档](../../sources/papers/duopra_arxiv_2611_25773.md)。
- [论文 HTML](https://arxiv.org/html/2611.25773v1)：§3–5、表 1、附录 C–F；[项目演示](https://cychen2003.github.io/duopra/)：两个精选回合并非整体指标。

## 推荐继续阅读

先读附录 E 的流式评测口径，再对照附录 F 的训练阶段对比与中途纠正案例。设计机器人验收时，结合[工具使用接口](../methods/agent-tool-use-interface.md)把执行和播报各自作为事件记录。

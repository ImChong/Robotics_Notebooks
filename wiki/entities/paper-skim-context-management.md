---
type: entity
project_id: skim-context-management
project: https://rpent-skim.github.io/
arxiv: "2612.39037"
code: https://github.com/RLinf/RPent/tree/dev/rpent-skim
code_scope: "dev/rpent-skim: rpent/planner/context/skim"
project_distinction: "SKIM 独立论文的上下文选择模块，区别于 RPent 通用框架及其 Lento、Harness-VLA 等论文方法。"
tags: [paper, robot-use-agent, context-management, memory, inference, manipulation, tsinghua, agibot, zju, sysu, pku, sjtu, striding-ai]
institutions: [tsinghua, agibot, zju, sysu, pku, sjtu, striding-ai]
authors:
  - "Jiaji Rao"
  - "Shengbang Liu"
  - "Yixian Zhang"
  - "Xinyu Shi"
  - "Chang Ge"
  - "Yuyang Yan"
  - "Yufan Chen"
  - "Zhilong Wan"
  - "Wenbo Li"
  - "Wenhao Tang"
  - "Yang Zhao"
  - "Gongyue Teng"
  - "Feng Gao"
  - "Ziyu Xiong"
  - "Guanghui Ren"
  - "Maoqing Yao"
  - "Yu Wang"
  - "Wenbo Ding"
  - "Chao Yu"
status: complete
updated: 2027-01-02
summary: "SKIM 对冻结的 robot-use agent 选择任务相关的原始多模态历史，以累计分数覆盖率而非固定记录数裁剪，并组织稳定 KV 前缀；论文报告六个桌面真机设置等权成功率 58.3%→71.7%。"
original: ../../sources/papers/skim_2612_39037.md
sources:
  - ../../sources/papers/skim_2612_39037.md
  - ../../sources/sites/rpent-skim.md
  - ../../sources/repos/rpent-skim.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
  - ../concepts/robot-use-agent.md
  - ./paper-lento-1.md
  - ./paper-harness-vla.md
  - ./paper-pear-go.md
  - ./paper-instant-rua.md
---

# SKIM：选择而非压缩的长程机器人智能体上下文管理

## 一句话定义

SKIM 保留当前观测与稀疏关键历史记录，向冻结的 robot-use agent 提供紧凑决策上下文；不是训练新动作生成器，也不是用文本摘要替代所有历史图像。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| SKIM | Selective Key Information Management | 根据各模态分数累计覆盖选择历史 |
| RUA | Robot-Use Agent | 通过工具与观测反馈操控机器人 |
| KV | Key-Value | 注意力缓存，用于复用稳定输入前缀 |
| SAC | Soft Actor-Critic | 学习每轮选择覆盖阈值的强化学习方法 |
| OOD | Out-of-Distribution | 与训练任务不同的评估条件 |

## 为什么重要

固定目标、近似 Markov 的桌面操作中，已完成操作多反映在最新视觉与状态；关键历史可能仅是一张此前未被遮挡的图像、上一次抓空的反馈或阶段目标。全文堆叠可能带来重复推理，而生成摘要又可能损失位置细节。SKIM 的切入点在模型请求层，适合作为已有接口和控制器之上的独立优化。

## 核心信息

| 项 | 内容 |
|---|---|
| 论文 | [arXiv:2612.39037v2](https://arxiv.org/abs/2612.39037v2)，2026-12-30 |
| 机构 | 清华大学（Tsinghua University）、智元机器人（AGIBOT）、浙江大学（Zhejiang University）、中山大学（Sun Yat-sen University）、北京大学（Peking University）、上海交通大学（Shanghai Jiao Tong University）、跨步智能（Striding AI） |
| 作者 | Jiaji Rao、Shengbang Liu、Yixian Zhang 等（完整 19 人署名见原文及 frontmatter） |
| 方法 | SKIM-Zero 无新增训练；SKIM-Adapt 用 SAC 学习阈值；高层 agent 权重均冻结 |
| 公开实现 | [RPent dev/rpent-skim](https://github.com/RLinf/RPent/tree/dev/rpent-skim)，Apache-2.0，支持范围小于论文；未见作者训练的 Adapt checkpoint |

## 核心机制

把视觉观测 I、文本计划 T、动作反馈 A、经验记忆 M 的外部历史分别评分。视觉结合目标相关性、同相机帧新颖性；文本结合目标相关性、重要事件及相关性门控的新颖性；动作结合状态变化及失败/结果事件；记忆结合当前计划相关性。公式 (2) 对每一通道先降序排序，再保留累计分数达到总分数乘覆盖阈值的最小集合。同分优先近期；历史本身不删除，保留完整当前观测，工具调用与结果配对。

```mermaid
flowchart LR
    hist["外部历史：图像 / 文本 / 动作 / 记忆"] --> score["各通道独立评分"]
    threshold["固定阈值或 SAC 阈值策略"] --> choose["累计分数质量覆盖"]
    score --> choose
    choose --> render["保留关键记录并重排"]
    prefix["稳定前缀与经验记忆"] --> render
    cur["完整当前观测"] --> render
    render --> agent["冻结机器人智能体"]
    agent --> robot["现有动作工具与执行器"]
    robot --> cur
    robot --> hist
```

- 阈值不是 token 预算：分数 0.60、0.25、0.10、0.05 时，0.8 选择前两条，保留的是 85% 分数质量而非 80% 条数。实际 token 数受视觉分辨率、序列化和保护项影响。
- SKIM-Zero 论文仿真三动态通道阈值 0.1、真机 0.01，记忆阈值 1。附录区分全零分数和记忆例外；公开 CLI 只允许 (0,1]，不能直接设置形式化的 0。
- SKIM-Adapt 的 MLP 根据历史数量、上一轮阈值/评分、阶段/恢复提示与缺失值指示动态调整 I/T/A；SAC 用成功门控的终端奖励训练（成功基础 1 分，加 token 与时间节省各 0.4 倍的截断项，失败为 0）。评估时不在线更新演员参数。
- 稳定前缀组织规则、工具与目标，经验记忆在前，动态历史按时序并保持 call/result 完整，当前观测在末；服务商缓存是否命中仍取决于内容与服务。

## 实验与评测

| 论文协议 | Full History → SKIM-Zero / Adapt |
|---|---|
| LIBERO-10（每范式 60 次 / 每方法） | Policy Orchestration 61.67→73.33%；Agent-as-Policy 80→80%；Code-as-Policy 51.67→65%。三者平均 +8.3 个百分点，输入 token −53.0%、耗时 −24.4%。 |
| RoboCasa365 | 每范式 Atomic 180 对、Composite-seen 80 对；后者 Code-as-Policy 成功率 37.5→35%，不是全任务无损。 |
| 真机六设置 | 五项各十次/每方法，YAM 排瓶三次；等权任务均值 58.3→71.7%，每任务平均 token −73%、耗时 −55%。 |
| Dual-Franka · 12 物品整理 | 3/10→7/10；平均 18.54M→4.33M 输入 token，3101.33→1370.43 秒；成本仅来自双方成功的配对。 |
| SKIM-Adapt · LIBERO-10 | Task 2：低阈 66.67%、高阈 100%、Adapt 100%；九个未见任务三种子：55.56%、66.67%、62.96%；Adapt 241.91 s，成功率不及高阈版本。 |

论文附录 C 的统计协议：成功以环境/人工判定为准，成功率统计全部有效执行；token 和耗时比较只保留双方成功配对，token 缺失还会额外剔除，输入 token 含已缓存但不含输出 token。真机布局与本体复位后顺序执行，不等于未知布局泛化。论文图 8 的 w/o cache 同时改变闭环请求数；独立的固定请求回放才观察到 98.17–99.80% 缓存命中与单次请求延迟减少 20.3–47.5%。另有 3 次成功回合的单请求 payload 估算缩减约 97.7%，不是完整回合实际网络流量。

## 对比

Full History 保留每次历史调用和视觉观察；SKIM-Zero 使用固定的各模态累计分数覆盖阈值，SKIM-Adapt 则按历史状态选择阈值。表中的 RoboCasa365 组合任务与九个未见任务结果说明，自适应选择不保证始终优于固定高阈值或全历史；应按同任务、同种子分别比较成功率和共同成功样本的成本。

## 结论

**SKIM 的主要价值是给固定目标的长程 RUA 做可审计的选择与预算管理，而不是让模型本身更聪明。**

- 优先保持当前观测、失败反馈、工具回执等内容完整，再按每模态的分数质量而不是固定年龄裁剪过去记录。
- 将选择耗时、序列化、缓存命中、模型端时延与实际回合成功率分开报告；缓存 token 数与付费金额也不能直接等同。
- 先测试固定阈值与 Full History；再试自适应策略，在未见任务上与高低阈值做同种子对照。
- 低阈值可能丢掉稀疏关键证据，应保留保护规则，并检查短任务和目标切换等反例。
- 真机结果属于桌面任务高层规划循环，不能解释为人形关节控制频率或运动稳定性提升。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as RPent CLI
    participant Proc as SkimProcess
    participant Proxy as SkimProxy
    participant Select as SkimSelectionStrategy
    participant API as Codex 模型服务
    participant Robot as Robot Tool
    CLI->>Proc: 校验配置并启动会话子进程
    Proc->>Select: 初始化适配器并预热 CPU encoder
    Proc->>Proxy: serve 并写 ready URL
    CLI->>Proxy: 完整 Responses input
    Proxy->>Select: compact_request
    Select->>Select: 保护最近观测与故障，评分并保留 call/result
    Select-->>Proxy: 重排紧凑 input
    Proxy->>API: 转发模型请求
    API-->>Proxy: 流式响应和 usage
    Proxy-->>CLI: 转发响应并记录耗时
    CLI->>Robot: 工具调用
    Robot-->>Proc: observe_result 记录下一轮证据
```

对照固定源码目录中的 runtime.py、proxy.py、strategy.py、selection.py；见 [源码归档](../../sources/repos/rpent-skim.md)。该流程使用隔离代理选择模型输入，不修改机器人底层安全或控制接口。

## 工程实践

- 按官方指南安装 `robot-libero infra-skim`，固定分支版本，在 LIBERO-PRO 的 Object task 先以 0.1 的动态阈值运行，并保持 `rho-memory=1`；对比同种子全历史策略。成本须包括选择、预热、API 与工具执行耗时。
- 源码支持完整 input 历史，不支持只传 previous_response_id。CPU 特征提取是新增耗时，应在真实请求记录中测量，不按纯模型 FLOPs 推断。
- 实现保留最近两步与故障证据；不设置固定 token 上限的替代方案仍须检查请求长度边界。通过固定任务状态和故障回放验证每轮选择前后是否保留重试条件。
- 公开分支 35 个 Python 模块/测试文件 AST 检查成功，40 个上游文件 blob SHA 核对通过；隔离直接运行原选择函数 9 项 CPU 断言成功。未执行完整 pytest、模型服务、仿真或真机。

## 局限与风险

- 仅验证固定目标、桌面操作任务；用户执行中改变目标、复杂接触或其他本体的历史需求不同。
- 指标为作者报告；53% token 与 24.4% 耗时来自特定 LIBERO-10 口径，73%/55% 来自六个真机任务等权成本比较，不能外推所有 RUA 任务。
- 论文三范式与 AGIBOT G2 的真机实验超出公开指南支持矩阵（固定阈值 Dual-Franka/YAM、仿真 LIBERO/RoboCasa）；公开分支未发现作者 Adapt 权重、完整评测轨迹或全套实验的可下载资产。
- 当前选择按相关性代理与事件规则，低分不等于信息一定不重要；安全急停、时限、底层控制闭环必须独立于模型请求。公开代码不等于闭源 agent 权重可下载。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：在选择历史时保留完整的工具请求、回执、错误及其身份关联，不把上下文裁剪等同于更改执行器契约。
- [Robot-Use Agent](../concepts/robot-use-agent.md)
- [Lento 1.0](./paper-lento-1.md) · [Harness-VLA](./paper-harness-vla.md)（共享 RPent 基础设施，独立方法）
- [PEAR-Go](./paper-pear-go.md) · [Instant-RUA](./paper-instant-rua.md)
- [VLA 纵深路线 Stage 4](../../roadmap/depth-vla.md)

## 参考来源

- [16 页论文与附录归档](../../sources/papers/skim_2612_39037.md)
- [项目页](../../sources/sites/rpent-skim.md)
- [固定原始源码及公开复现指南](../../sources/repos/rpent-skim.md)

## 推荐继续阅读

- [v2 原论文](https://arxiv.org/abs/2612.39037v2)
- [RPent SKIM 用户指南](https://github.com/RLinf/RPent/blob/e13e4b48baeb70b59252fe8cbcbf1590aadbec0d/docs/source-en/rst_source/guides/skim.rst)

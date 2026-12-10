---
type: entity
tags: [typesafe-ai, jev, system-one-model, llm-agents, agent-infrastructure, open-source, decision-api]
status: complete
updated: 2026-11-30
related:
  - ./valen.md
  - ./laya.md
  - ../concepts/behavior-tree-vla-orchestration.md
  - ./deepseek-harness.md
  - ./agent-lightning.md
  - ./mattpocock-skills.md
  - ../concepts/ai-auto-research.md
  - ../methods/vla.md
  - ./dimensional-can-jev-nav-benchmark.md
  - ./paper-navjev-efficient-vln-jev.md
  - ./dimensionalos-dimos.md
  - ../tasks/vision-language-navigation.md
  - ./paper-so-arena.md
original:
  - ../../sources/blogs/typesafe_ai_introducing_system_one_models_jev.md
  - ../../sources/sites/langsmith-decision-models.md
sources:
  - ../../sources/sites/langsmith-decision-models.md
  - ../../sources/blogs/typesafe_ai_introducing_system_one_models_jev.md
  - ../../sources/sites/typesafe-ai.md
  - ../../sources/repos/typesafe-sdk-js.md
  - ../../sources/repos/typesafe-sdk-python.md
  - ../../sources/repos/typesafe-ai-skills.md
  - ../../sources/repos/awesome-jev.md
  - ../../sources/repos/awesome-jev-heyjunpenn.md
  - ../../sources/repos/awesome-jev-yibie.md
  - ../../sources/repos/laya.md
  - ../../sources/sites/dimensional_research_can_jev_nav.md
  - ../../sources/papers/navjev_arxiv_2609_34969.md
  - ../../sources/repos/jev-drone.md
  - ../../sources/sites/jev-drone.md
  - ../../sources/repos/jevpilot.md
  - ../../sources/sites/jevpilot.md
  - ../../sources/repos/jev-robotics-demo.md
  - ../../sources/papers/so_arena_arxiv_2611_15777.md
summary: "Jev 是 TypeSafe AI 首个 System One Model：并行采样、schema 约束的类型安全结构化决策 + 校准概率，用 RLCD 训练；官方 JS/Python SDK 与 Agent Skills 已 MIT 开源，模型为早期访问 API（非权重开放）。开源对照见 [Laya](./laya.md)、多模态开源延伸 [Valen](./valen.md)。"
---

# Jev（TypeSafe AI · System One Model）

**Jev** 是 [TypeSafe AI](https://typesafe.ai/) 发布的首个 **System One Model**（2026-09-15 官宣早期访问）：面向 **软件自动化** 的「前沿智能函数调用」——**非结构化 state 进，预定义 schema 的 typed probabilistic decisions 出**。相对自回归 LLM，官方宣称在 System One 形任务上可达 **40–200× 更低延迟**、**~两个数量级** 成本优势（workflow eval 峰值 **193.6× faster / 444.6× cheaper**）。

## 一句话定义

**Jev** 不是生成字符串的聊天模型，而是在 **单次并行查询** 中返回 **类型安全、带校准概率** 的多字段决策，供普通代码当作 **smart if-statement / 路由 / 评分 / guardrail** 直接消费。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| S1 | System One (Model) | TypeSafe 新模型类：机器原生快速结构化决策 |
| RLCD | Reinforcement Learning for Calibrated Decisions | 校准决策强化学习；相对 RLHF/RLVR 的训练目标 |
| RLHF | Reinforcement Learning from Human Feedback | 人类偏好优化；Chat 类 LLM 主流路线 |
| API | Application Programming Interface | `systemOne` / `system_one` HTTP 调用面 |
| CFG | Classifier-Free Guidance | 推理可选 `--task.guidance-scale`（LLM 侧类比） |
| MTok | Million Tokens | 定价单位；Jev 输入约 $0.042/MTok（官方 2026-09） |

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | TypeSafe AI（旧金山）；创始人 Diogo Almeida（前 OpenAI） |
| 类型 | System One 决策 API + 官方 SDK / Agent Skills |
| 文档 | <https://docs.typesafe.ai/> |
| 介绍 | <https://typesafe.ai/blog/introducing-system-one-models-and-jev> |
| JS SDK | <https://github.com/typesafe-ai/typesafe-sdk-js>（`@typesafe-ai/sdk`，MIT） |
| Python SDK | <https://github.com/typesafe-ai/typesafe-sdk-python>（`typesafe-sdk`，MIT） |
| Agent Skills | <https://github.com/typesafe-ai/skills>（MIT） |
| 开源结论 | **SDK/Skills 已开源**；**Jev 权重未公开**，早期访问需 `TYPESAFE_API_KEY` / waitlist |

## 为什么重要（对本知识库读者）

- **与字符串 agent 分层：** 本库已收录 [DeepSeek Harness](./deepseek-harness.md)、[Agent Lightning](./agent-lightning.md) 等 **LLM 轨迹 / RL** 栈；Jev 占 **更底层决策面** — 在 harness **之外**用 typed probability 做分类、路由、置信度门控，而不是让 LLM 每次吐 JSON 再 parse。
- **机器人编排对照：** [行为树 × VLA 编排](../concepts/behavior-tree-vla-orchestration.md) 用 BT 管「何时跑哪段技能」；Jev 适合 **毫秒级** 的 **条件分支**（是否 escalate、选哪条子流程、guardrail 分数），与 VLA chunk **异步** 并存。
- **Real-time 边界：** 官方 **70–500 ms** 端到端宣称使 **游戏/交互 demo**（Doom bot、Wikiracing）与 **在线 guardrail** 成为可能；与秒级 LLM 推理形成鲜明对照（数字以官方 workflow eval 为准）。

## 核心原理

### System One vs Chat LLM

| | Chat LLM | Jev (System One) |
|---|----------|------------------|
| **输出** | 自由字符串 | **预声明 schema** 的结构化值 |
| **类型安全** | 需 JSON mode + 校验 | **不可能** 产出 schema 外类型（官方声称） |
| **置信度** | 常过度自信 | **每条答案带校准概率** |
| **采样** | 逐 token 自回归 | **并行** 一次出齐各字段 |
| **典型用途** | 人机对话、copilot | **代码内自动化、map-reduce、实时分支** |

训练算法 **RLCD（Reinforcement Learning for Calibrated Decisions）** 优化 **校准决策** 而非人类偏好写稿或纯 verifiable string reward。

### 流程总览

```mermaid
flowchart LR
  STATE["Program state\n(dict / 结构化上下文)"]
  Q["Questions schema\nChoice / 字段定义"]
  JEV["Jev API\n并行采样"]
  ANS["Typed answers\n+ probabilities"]
  CODE["宿主代码\nif / route / escalate"]

  STATE --> JEV
  Q --> JEV
  JEV --> ANS --> CODE
```

### API 形态（SDK 对齐）

```typescript
// JS: @typesafe-ai/sdk
client.systemOne({
  state: { document: "..." },
  questions: {
    category: choice("What is this ticket about?", {
      billing: null, technical: null, other: null,
    }),
  },
});
```

Python 等价：`TypeSafeClient.system_one` + `Choice`（见 [`typesafe-sdk-python`](../../sources/repos/typesafe-sdk-python.md)）。

## 工程实践

| 项 | 建议 |
|----|------|
| **准入** | 官网 waitlist → `TYPESAFE_API_KEY` |
| **JS** | Node **≥20**；`npm install @typesafe-ai/sdk` |
| **Python** | `uv add typesafe-sdk`；context manager `with TypeSafeClient()` |
| **Agent 集成** | `typesafe-ai/skills` → Claude Code 插件或 `npx skills add` |
| **置信度门控** | 高置信自动执行，低置信 **human review**（官方推荐模式） |
| **Workflow 组合** | 多字段独立 question + 代码侧概率阈值 → 离散分支（见官方 workflow evals） |
| **高基数选择** | cardinality **≤255**；更高基数可用两阶段 score-then-choose |

## 源码运行时序图

> 源码依据：[`typesafe-ai/typesafe-sdk-python@023fdc92`](https://github.com/typesafe-ai/typesafe-sdk-python/tree/023fdc92) `src/typesafe_sdk/_core/client/sync/client.py`（`TypeSafeClient.system_one`）与 `_core/transport.py`。

```mermaid
sequenceDiagram
    autonumber
    actor App as 应用 / Agent
    participant SDK as typesafe-sdk\n(JS or Python)
    participant API as TypeSafe API\n(Jev)
    participant Code as 业务逻辑

    App->>SDK: systemOne(state, questions)
    SDK->>API: HTTPS + TYPESAFE_API_KEY
    Note over API: 并行采样\nschema 约束输出
    API-->>SDK: answers + probabilities
    SDK-->>App: typed response
    App->>Code: if confidence > τ then act else escalate
```

节点对齐官方 SDK README 的 Quickstart；模型侧为 **托管 API**，非本地权重推理。

## 评测与官方证据（摘要）

- **Workflow evals：** 固定 Python workflow 图；参考概率为 GPT-6 Astra + Fable 5.1 平均；Jev 在 **成本–智能** Pareto 前沿（细节见官网 workflow evals 站点）。
- **Side-by-side：** 并行字段概率 vs GPT-5.6 Terra 自回归（简化 state/query 演示）。
- **类型错误率：** LLM 侧来自 OpenRouter 统计；Jev 侧 schema 匹配 **0%**（结构性保证，非经验估计）。
- **Demo：** Doom ~10 QPS；Wikiracing 多步链接选择。

### 综合能力与决策可靠性基准（SO-Arena）

- **[SO-Arena](./paper-so-arena.md)（arXiv:2611.15777v1，2026-11）：** 跨 11 领域、2,919 任务评测 System One 模型的能力分 C 与决策可靠性分 R（由选项序稳定性 S 与无答案辨别力 N 合成）。18 个完整测得 R 的模型中 **JevAny-27B** 可靠性排名第一，而能力分领先者仅列可靠性第七，证明能力高分不等于结构化拒答与序稳健性；作者 H100 batch=1 计时显示开源 System One 平均单题 <0.3 s（不直接构成机器人实时控制保证）。

### 机器人导航（第三方基准）

- **[Can Jev Nav? / Nav Arena](./dimensional-can-jev-nav-benchmark.md)（Dimensional，2026）：** Habitat **327** object-goal 任务；Jev **2 Hz typed drive**（无 tool）得 **mean SPL 0.263 / 45.9% arrived**，低于 **Dimcode 导航 tool（0.743 / 88.4%）** 与 **Pi+Astra（0.522 / 76%）**；**&lt;10 m** 子集 **71.1% arrived**、**~$0.055/run**。报告强调 **WorldState 须 robot-frame + 语言 helper**（否则 Jev 完成率骤降）。
- **[NavJev](./paper-navjev-efficient-vln-jev.md)（同济，arXiv:2609.34969）：** VLN-CE 上 **ACVC + DASM + Jev** → **27.0% SR / 22.4% SPL**，**0.65 s/步**；真机小样本 **SR 50%**。展示 Jev 在 **指令跟随 VLN** 而非仅 object-goal 上的 typed 用法。

## 仿真机器人与自动驾驶应用示例

以下项目展示 Jev 作为低频结构化判断模块，如何与常规仿真、感知和控制代码组合。它们是仿真或浏览器演示，不能据此推断真实无人机、汽车或机械臂已达到同等性能。

- **[jev-drone](../../sources/repos/jev-drone.md)：** MuJoCo 中的 Skydio X2 四旋翼仅靠机载相机飞越障碍路线。视觉场景提取约 **15 Hz**、安全引导 **50 Hz**、几何飞控 **500 Hz**；Jev 约 **2.5 Hz** 提供战术判断，安全反射始终由普通代码掌控。作者报告的 65 秒单次运行包含 80 次 Jev 调用；README 同时披露早期简化赛道的三种子对照未见 Jev 优势，且运行间方差较大。
- **[JevPilot](../../sources/repos/jevpilot.md)：** Three.js 浏览器驾驶模拟器将候选路径、道路边界、交通灯和周围车辆压缩为表格交给 Jev 选择方向与速度；几何和控制计算留在本地。交互繁忙时请求最高约 **4 Hz**，道路空闲时约 **1.5 Hz**。仓库支持本地启动，托管演示需要登录；这不是实车自动驾驶验证。
- **[Jev vs LLM: Robot Arm Control](../../sources/repos/jev-robotics-demo.md)：** MuJoCo 中的 Franka 机械臂与 Allegro 灵巧手堆叠方块。代码生成小幅候选动作并在物理副本中预演，再由 Jev 选择动作、抓放时机与完成判断；对照 LLM 则通过工具逐步操作。仓库报告的各一条记录中两者均完成任务，因此时间和成本数字是演示记录，不能视为统计性基准。

这三个例子共同体现分层边界：将候选生成、状态提取、仿真推进、硬实时控制和安全约束留在可测试代码中，再让 Jev 在有限、明确的选项中作较低频决策。

## 社区资源目录

- [heyjunpenn 的 Awesome Jev](../../sources/repos/awesome-jev-heyjunpenn.md)：按 SDK、应用、仿真及评测等分类的开源项目目录，并提供多语言网站。
- [yibie 的 Awesome Jev](../../sources/repos/awesome-jev-yibie.md)：按实际应用领域组织的项目与实践清单，设有机器人分类；收录并不等于验证或推荐。

两个清单为独立社区项目，条目可能重叠；性能、许可与真机适用性须回到各原项目核对。

## 局限与风险

- **非通用 LLM：** 放弃自由文本生成；创意写作、长链 CoT 解释、开放式 chat **不是主场景**。
- **早期访问：** 定价/可用性/区域（官方称西海岸服务）可能变化；**193.6× / 444.6×** 为 workflow 基准上界，生产增益需自测。
- **权重未开源：** 无法本地部署或微调 Jev；依赖 TypeSafe  SLA 与 API 稳定性。
- **Workflow 偏差：** 公开 workflow 由 TypeSafe 能力团队编写，可能存在选择偏差（博客自述）。
- **与具身 VLA 关系：** Jev **不输出关节/action chunk**；长距导航 **SPL 仍弱于规划/tool**（见 [Can Jev Nav?](./dimensional-can-jev-nav-benchmark.md)）。适合 **短程 drive 分支、VLN waypoint 选择（NavJev）** 或与 **A\*/Nav2/Dimcode** 分层。

## LangSmith 网关接入

[官方决策模型文档](https://docs.langchain.com/langsmith/llm-gateway-decision-models)将 Jev 接入 System One API，使用工作区范围的 LangSmith 密钥及 TypeSafe 供应商凭据。输入是状态和带名称的问题，输出按问题为真假概率、有限选项或评分。OpenAI Decisions 是另一个 API，不能照搬请求格式。结构化输出符合类型不代表判定正确；用人工标签校验阈值和误报，再用于产品决策。

## 关联页面

- [LangSmith 平台](./langsmith.md)与 [Agent Lake](./agent-lake.md)：用结构化判定筛查行为，和其他评测证据结合。


- [Valen（万澜 · 多模态 System One）](./valen.md) — Apache 2.0 + Qwen3.5 视觉决策头；受 Jev 启发，权重与 100k 数据开源
- [Laya（开源 System One 对照）](./laya.md) — Apache 2.0 权重自托管；README 含与 Jev 的公开 benchmark 对照
- [行为树 × VLA 编排](../concepts/behavior-tree-vla-orchestration.md) — BT 宏流程 vs Jev 毫秒级 fuzzy 分支
- [DeepSeek Harness](./deepseek-harness.md) — 字符串 agent 运行时；可与 Jev 决策层叠加
- [Agent Lightning](./agent-lightning.md) — LLM agent RL；与 Jev 决策 API 不同层
- [Matt Pocock Skills](./mattpocock-skills.md) — 同类「agent 技能包」生态参照
- [VLA 方法页](../methods/vla.md) — 连续控制 vs 离散 typed 决策分工
- [Can Jev Nav?（Nav Arena）](./dimensional-can-jev-nav-benchmark.md) — Habitat 上 Jev vs Dimcode vs Pi agent
- [NavJev 论文](./paper-navjev-efficient-vln-jev.md) — VLN-CE typed waypoint 选择
- [DimOS](./dimensionalos-dimos.md) — 评测运行时与 Go2/Habitat 导航栈
- [SO-Arena](./paper-so-arena.md) — System One 能力谱系 C 与决策可靠性 R（S/N）基准，JevAny-27B 可靠性领先

- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)：了解技能被调用时的任务流程与反馈。

## 参考来源

- [Introducing System One Models & Jev（官方博客）](../../sources/blogs/typesafe_ai_introducing_system_one_models_jev.md)
- [Can Jev Nav? 站点归档](../../sources/sites/dimensional_research_can_jev_nav.md)
- [NavJev arXiv 归档](../../sources/papers/navjev_arxiv_2609_34969.md)
- [TypeSafe AI 站点归档](../../sources/sites/typesafe-ai.md)
- [typesafe-sdk-js](../../sources/repos/typesafe-sdk-js.md)
- [typesafe-sdk-python](../../sources/repos/typesafe-sdk-python.md)
- [typesafe-ai/skills](../../sources/repos/typesafe-ai-skills.md)
- [Awesome Jev（heyjunpenn）](../../sources/repos/awesome-jev-heyjunpenn.md)
- [Awesome Jev（yibie）](../../sources/repos/awesome-jev-yibie.md)
- [Awesome JEV（社区）](../../sources/repos/awesome-jev.md)
- [Awesome JEV 中文（社区）](../../sources/repos/awesome-jev-zh.md)
- [SO-Arena 论文归档（arXiv:2611.15777v1）](../../sources/papers/so_arena_arxiv_2611_15777.md) — System One 模型能力与可靠性基准（2026-11-19）

## 推荐继续阅读

- [TypeSafe 文档](https://docs.typesafe.ai/)
- [Awesome JEV 策展站](https://omnijev.github.io/awesome-jev/)
- [官方介绍博文](https://typesafe.ai/blog/introducing-system-one-models-and-jev)

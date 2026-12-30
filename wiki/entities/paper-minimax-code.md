---
type: entity
project_id: minimax-code
arxiv: "2612.13801"
venue: "MiniMax Technical Report (arXiv:2612.13801v1)"
status: complete
updated: 2026-12-30
tags: [paper, minimax, coding-agents, harness, agent-infrastructure]
code: https://github.com/MiniMax-AI/minimax-code
project: https://code.minimax.io/about
docs: https://code.minimax.io/docs/bunny/overview
summary: "MiniMax Code 将编码智能体的效率拆成 token 消耗、人类注意力和能力复用三层，其 Bunny 协调器以单一主对话、一层直派、软硬异步压缩、持久账本与 M4+Flash 分工降低多任务协调开销。"
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-skill-packaging.md
  - ../concepts/agentic-software-factory-harness.md
  - ../concepts/coding-agent-orchestration-and-cognitive-oversight.md
  - ./paper-minimax-m4.md
sources:
  - ../../sources/papers/minimax-code-technical-report.md
  - ../../sources/repos/minimax-code.md
  - ../../sources/sites/minimax-code.md
  - ../../sources/blogs/wechat_ai_nomad_shijie_minimax_bunny_2026-12-24.md
  - ../../sources/blogs/wechat_ai_youmin_shijie_minimax_bunny_2026-12-10.md
original:
  - ../../sources/papers/minimax-code-technical-report.md
  - ../../sources/repos/minimax-code.md
---

# MiniMax Code：面向智能体效率的执行框架工程 | MiniMax Code: Harness Engineering for Agent Efficiency

[技术报告](https://arxiv.org/abs/2612.13801v1) · [源码](https://github.com/MiniMax-AI/minimax-code) · [Bunny 官方文档](https://code.minimax.io/docs/bunny/overview)

## 一句话定义

MiniMax Code 是编码智能体执行框架；技术报告（`arXiv:2612.13801`）把模型能力与框架效率分开，在质量可比下衡量每单位 token、人类注意力（核心实现为 **Bunny** 常驻协调器）或复用投入能交付多少可验收工作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PTC | Programmatic Tool Calling | 在程序侧组织多次工具调用，只把需要的结果送回模型 |
| MCP | Model Context Protocol | 外部工具接入协议，工具定义可按需加载 |
| CLI | Command-Line Interface | 终端交互和无界面执行入口 |
| ACP | Agent Client Protocol | 代理与编辑器等客户端对接的协议 |
| BEAM | Beyond-Million-Token Memory Benchmark | 本文 §3.5 软压缩与原文检索实验采用的 1M 级长对话基准 |
| FIFO | First-In, First-Out | Bunny 任务队列按先进先出顺序释放并发槽位 |
| API | Application Programming Interface | §4.4 计价模型对比所采用的公开按量计费接口价格情景 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 稀宇科技（MiniMax） |
| 资料 | [arXiv:2612.13801v1](https://arxiv.org/abs/2612.13801v1)（2026-12-08），共 42 位作者，非同行评审论文；辅以共同作者谢世杰（Shijie Xie）2026-12-24 公众号 Bunny 拆解 |
| 核对版本 | 报告评测使用 0.8.0；公开源码核对 `328e8f7`（0.8.5）及 `83d6ef8`（2026-12-18，含 Bunny Coordinator Preview） |
| 代码许可 | 第一方默认 MIT；第三方组件保留各自许可 |
| 开源状态 | **部分开源：** 本地 CLI / SDK / ACP / 运行时及 Bunny Coordinator (Preview) 核心代码已开源；桌面服务、HTTP 入口、远端 IM（飞书/微信）通道适配器、云端 Always-On 沙箱与模型权重未公开 |

## 为什么重要

同一模型用不同工具表、缓存和验收流程完成任务时，评分相近不代表成本相近；而多会话并行时，瓶颈往往从机器算力转移到单核人类注意力。机器人研发中，这套方法适合离线代码、日志、仿真批跑与代码审查的研发工作流协调；它**不是**机器人运动策略、实时安全控制器或真机自主闭环。

## 核心原理

1. **Token 层（§3）。** 延迟加载工具定义，只给模型当前所需的接口；保持压缩周期内静态前缀稳定以命中提示词缓存；通过 PTC 避免把整段中间结果反复送回模型。原始 token、缓存读取和计价加权量分别统计。
2. **注意力层：Bunny 协调器架构（§3.5、§4.1）。** Bunny 在人与多个隔离任务会话之间维护唯一一条长期主对话，用四组运行时机制压低跨窗口切换开销 $A_{\mathrm{recap}}$：
   - **角色与工具硬边界：** 仅 Bunny 持有任务生命周期工具（create / send / cancel / stop / summarize）与结案权；浏览器、手机、桌面操作等重工具从协调器移除，由执行器侧白名单门禁硬拒；用户只看到经载荷校验的 `send_to_user` 输出。
   - **一层直派与持久状态账本：** 硬锁 depth-1 委派（禁止子任务嵌套派单），代码把用户原话与 ≤500 token 全局活跃约束注入每条派单；每个工作空间维护 `AGENTS.md`（共享规则）与抗压缩工作状态账本（用户纠正、约束与待答问题，含过期/替代/关闭原因），配合完整可检索历史对话。
   - **非阻塞排队、合批与重启恢复：** 每用户跨空间最多 20 个并发任务并按 FIFO 排队，等待人工输入的任务释放并发位（权衡是待拍板队列可能积压）；任务报告在轮次边界合批投递、不抢占正在进行的协调轮次且按 60 秒滑窗限频；磁盘水位线确保重启后未报完结项只补报一次、中断轮次报失败而不静默重跑。
   - **选择性升级与交付前结构化回报：** 重复报错或卡死仅标记状态块而不唤醒人；浏览器/桌面高风险升级限于**登录、支付、不可逆提交**三类。子任务以固定 schema（目标、逐项验收标准、状态、最终回复、交付路径）回报，超 4000 token 截为首尾各 800 token 并附全文指针。
3. **软硬异步压缩与 90/10 主从分工（§3.5、§4.4）。** 当协调器输入超过软线 $L_{\mathrm{soft}} = 0.6\,L_{\max}$ 时后台异步生成交接检查点（预算 $\le \min(0.2\,L_{\mathrm{soft}}, 25\text{k})$ token），并在下一轮开头替换段首交接头而不改写约束账本；硬线约 $0.95\,L_{\max}$。由于协调器与子任务上下文隔离，可独立绑定模型：约 10% token 的主控保留 M4，约 90% token 的子任务路由到 Flash 级模型。
4. **复用层（§5）。** 用[技能封装](../methods/agent-skill-packaging.md)、插件和 Mini Apps 固化已验证的流程。复用价值必须扣除编写、维护和每轮上下文开销；报告对该层主要提供分析模型与案例。
5. **质量门槛（§2.4）。** 将失败一并纳入开销统计，并用[编码智能体验证闭环](../methods/coding-agent-verification-loops.md)中的独立验收思路理解门槛；置信区间跨零不自动证明等效或非劣效。

```mermaid
flowchart LR
  User["单一长期主对话（用户）"] --> Coord["Bunny 协调器（M4, 约 10% token）"]
  Coord --> Guard["工具白名单门禁与 send_to_user 出口"]
  Coord --> Ledger["窗口外持久状态：任务图 / 工作状态账本 / 空间规则 / 原文检索"]
  Coord -->|"depth-1 派单（原话 + 约束）"| Pool["隔离任务会话池（Flash 级, 约 90% token）"]
  Pool -->|"FIFO <=20 并发 / 轮次边界合批"| Report["结构化 task-report（<=4k 或首尾各 800 token）"]
  Report --> Coord
  Ledger --> Compact["0.6 L_max 后台软压缩（保留账本）"]
  Compact --> Coord
  Guard --> User
```

### 共作者公众号补充机制（2026-12-24，非 `arXiv:2612.13801v1` 正文实证）

共同作者谢世杰（公众号「AI游民谢世杰」）在 2026-12-24 的架构拆解中补充了若干**未写入 `arXiv:2612.13801v1` 正文**的产品设计与规划细节，单列以便溯源区分：

- **事件驱动表述与三级打断门控：** 以持久化 `Inbox / Outbox` 描述按需唤醒与零模型门禁（忙时挂起、2 秒合批、打字不抢键盘），出口分 `L0 静默 / L1 知悉 / L2 打断`（L2 采用 ≤450 字金字塔汇报）。
- **克制主动性与空闲技能沉淀：** 派单前反问澄清，后台简报经零模型差量校验与 `<20%` 低额度熔断（仅走桌面 L1）；空闲期识别重复 ≥2 次流程生成 `SKILL.md` / 例程草案，随简报附确认卡。
- **额外基准与演进规划：** 提及 `LongMemEval-S`（`51.5% → 78.8%`）、影子回放（`84.5 → 90.6`）、59 题 / 75 评分卡上均衡推理档较极限档省 `43.1%` token、云端 7×24 Always-On（轻状态常驻云端 + 按需拉起弹性沙箱）；并转引 NBER `w35275`、Faros AI 2026、Atlassian 2026、ConPact（`arXiv:2608.11242`）、CooperBench（`arXiv:2601.13295`）与 `arXiv:2609.12205`（本库仅核验后三篇 arXiv 标题与摘要，未通读全文）。

### 共作者早期公众号复盘（2026-12-10，非英文报告受控实验）

《MiniMax Bunny：注意力约束下的规模化智能》中的示意公式 A=T+O、ρ/(1−ρ)（95% 忙碌度对应 19 倍积压）及内部统计不能归为论文基准。公众号作者报告：K=1 单任务63题、189次/臂，token 多31%–41%；344题弱主控主动求助率22%；三级套娃方案875→279行；自报覆盖9.4%、“必挑一错”改坏7/8题、3400+消息中位数488字对同事46字、约450字三层金字塔汇报阅读负担降78.6%。未在英文53页原报告中检出。两篇公众号原文分别归档，避免把不同日期的补充结果混作同一实验。

## 评测与对比

### Token 层与八框架对照（§6.5 / 附录 D.2）

| 设置 | 作者报告 | 读数边界 |
|---|---|---|
| 同一个 M4 检查点，8 个执行框架，230 项任务（表 15） | MiniMax Code 57.59%，Claude Code 58.18%；每分配任务的原始候选 token 为 20.68M 对 48.23M，少 57.1% | MiniMax Code 快照仅完结 229 项；token 分母仍是分配的 230 项。不含裁判或非 M4 辅助模型；不是实际账单或速度。 |
| 追加完整回合（附录 D.2） | MiniMax Code 完结 230 项后为 57.75%，比 Claude Code 低 0.43 个百分点，配对 95% bootstrap 区间为 −3.47 至 +2.61 | 区间允许一定幅度的下降；不能据此宣称无条件质量等同。 |
| 软压缩水位扫描（§3.5 表 6，适配版 BEAM 1M，8 对话 / 144 题，M3.1-Flash） | 开启原文检索下，`0.95 → 0.6 L_max` 主请求成本 `1.03× → 0.74×`（较同配 `0.95 L_max` −28%，较默认压缩 `1.00×` −26%），计入后台压缩综合 `0.77×`（−23%）；均值 `0.62 → 0.65`；关闭检索跌至 `0.47` | 不可与公开 BEAM 榜单直接比较；公众号简述将 `−28%` 笼统对应到早压缩降幅，需区分对照分母是同配 `0.95 L_max` 还是默认压缩。 |
| 注意力八组基准（§4.3 表 9，24 题 × $K\in\{3,5\}$，384 次运行） | Example A 下 Bunny 相对单会话折算注意力：`K=3` 为 `0.352×`（G5/G2）、`0.803×`（G6/G4）、`0.600×`（G7/G4）；`K=5` 为 `0.316×`、`0.667×`、`0.509×`（45 组参数零反转）。共享大窗 G8 在 `K=3` 膨胀至 `2.055×`（78,781 vs 35,927 首读 token），`K=5` 压为 `0.364×`（33,413 vs 88,191 首读 token，二元通过数 13/16 vs 15/16） | **非真人秒表计时**，而是基于模拟用户与可见边界文本的折算；每条件单轮运行、无预注册非劣效边界。 |
| 协调器/执行者 6 组搭配（§4.4 表 10，111 题 × 4 轮） | 基准 M4 High + M4 Medium `1.00×`（12.87 元/题，Q=0.700）；M4 + DeepSeek-V4.1-Flash-1017 为 `0.23×–0.28×`（Q=0.681–0.688）；M4 + M3.1-Flash 为 `0.37×–0.45×`（Q=0.676–0.689）；反向 Flash 主控 + M4 High 执行升至 `1.08×`（Q=0.654） | 公开 API 目录价情景（不含 MPlan 折扣），不是实际账单；DeepSeek+DeepSeek 点位未重跑 BrowseComp 交付提取；点估计不证明质量等效。 |

补充表 9 / 26：G2→G5 求解 token 增至 2.00–2.27 倍；G4→G6 的 Write+sw 从 14.50/9.75 min 降至 0；6 个 Bunny 单元中 5 个为 0.00 min（单窗 8.03–16.83 min）。跨并发 K=5/K=3 的折算注意力比 Bunny 为 0.893–1.300，单窗为 1.445–2.392。表 10 反配超过 94% token 仍在 M4 上。独立验收须与成本一起报告。

| 主控 + 执行 | 元/题 | 相对成本 | 均分 Q |
|---|---|---|---|
| M4 Medium + DeepSeek-V4.1-Flash-1017 High | 2.97 | 0.23× | 0.681 |
| M4 High + DeepSeek-V4.1-Flash-1017 High | 3.63 | 0.28× | 0.688 |
| M4 Medium + M3.1-Flash High | 4.73 | 0.37× | 0.676 |
| M4 High + M3.1-Flash High | 5.73 | 0.45× | 0.689 |

## 结论

**真正决定多任务代理可用性的，不只是单会话省 token，而是用确定性运行时边界接管协调、压缩回查与验收，把稀缺的人类注意力留给目标与拍板。**

1. **先分流 $K=1$ 与多任务并行** — 单件紧耦合任务直接开普通会话，盲目绕经协调器会引入纯轮次与前缀开销。
2. **软压缩的前提是可回查原话** — 表 6 中四档水位分差 ≤0.04，但关闭原文检索直接跌 0.18（`0.65 → 0.47`）。
3. **非对称配对方向不可反转** — M4 主控（约 10% token）+ Flash 执行（约 90% token）把 API 情景成本降至 `0.23×–0.45×`；反向配对既更贵（`1.08×`）又掉分。
4. **原始 token 降幅不等于账单、延迟或真人省时** — 表 9 注意力折算依赖模拟用户与可见文本模型，须等待真人计时研究核验。
5. **复用资产必须计入持有成本** — 技能、插件与 `AGENTS.md` 若缺乏维护，上下文膨胀与规则腐烂会反噬效率。
6. **把论文与共作者博客口径分开读** — `Inbox/Outbox`、`L0/L1/L2`、`LongMemEval-S` 与云端 Always-On 路线属于公众号补充，复现与引用时应标注是否落在 `arXiv:2612.13801v1` 正文。

## 源码运行时序图

固定源码快照核对了两套入口：[328e8f7](https://github.com/MiniMax-AI/minimax-code/tree/328e8f73de9aa993a94533d7f387b953cd0d0456)（普通 `mcode exec` 单会话路径）与 [83d6ef8](https://github.com/MiniMax-AI/minimax-code/tree/83d6ef8)（2026-12-18，含 `bafeb38` 同步的 **Bunny Coordinator Preview**）。

### 路径 A：普通 `mcode exec` 单会话

```mermaid
sequenceDiagram
  participant User as 开发者
  participant Entry as cli/run-exec-command.ts
  participant Runner as headless/runner.ts
  participant Runtime as 本地 runtime adapter
  User->>Entry: 提交普通 exec 任务
  Entry->>Entry: 解析调用、工作区、配置与取消信号
  Entry->>Runtime: createTuiRuntime 初始化 headless 运行时
  Entry->>Runner: runTuiExec
  Runner->>Runtime: 检查访问、解析会话与模型
  Runner->>Runtime: 通过 coordinator.execute 运行会话轮次
  Runtime-->>Runner: 事件与终止状态
  Runner-->>User: 投影并编码结果，返回退出状态
```

### 路径 B：Bunny 协调器派发与合并回报（`83d6ef8`）

```mermaid
sequenceDiagram
  autonumber
  participant User as 用户主对话
  participant Bunny as BunnyService / 主会话
  participant Guard as local-coordinator-tool-guard.ts
  participant Assign as AssignmentService
  participant Worker as 隔离任务会话
  participant Report as AssignmentReportService
  participant Compact as bunny-compaction-features.ts
  User->>Bunny: 下达需求（经 BunnyService.ensure 串行化根会话）
  Bunny->>Guard: 调用受控工具（白名单外重工具被拒绝）
  Bunny->>Assign: local-assignment-tools.ts -> AssignmentService.create
  Assign->>Worker: 注入原话与空间 context.md，启动任务
  Worker-->>Report: 轮次终态与产物（含 done_when 机检标记）
  Report->>Report: 主会话忙碌时入 batch 等待，边界合批
  Report-->>Bunny: 投递结构化 task-report
  Bunny->>Compact: 越过软线时读取账本/快照/检索索引异步重建段首
  Bunny-->>User: 经 send_to_user 输出汇总或待拍板项
```

说明：以上两图对齐公开仓实际模块边界（`local-runtime-v2` 与 `agent-tools`）；远端 IM 通道适配器、桌面产品服务与云端 handoff 均不在公开仓中，未画入时序图。

独立复核路径由 `review_dispatch` / `assignment_claim_verdict` 接续任务产物及机检条件；`local-bunny-space-tools.ts` 提供事项空间工具，`bunny-composition.ts` 组装协调器。完整桌面 UI 与远端 Apollo 策略服务未公开。

## 工程实践

比较两套研发型智能体时，固定模型检查点、任务、输入、截止条件及独立测试，分开记录验收率、全部尝试的 token、人工审批与返工时间。若迁移 Bunny 式协调模式，先在隔离 worktree 和只读日志/代码审查任务中验证，明确约束账本和 `done_when` 机检项，不给开发代理真机控制权限。

## 局限与风险

- **开源边界：** `MiniMax-AI/minimax-code`（`83d6ef8`）开放了本地 CLI / SDK / ACP 与 **Bunny Coordinator (Preview)** 核心运行时，但 `DesktopService`、HTTP 入口、飞书/微信等远端 IM 连接器、云端 Always-On 弹性沙箱、完整评测集与模型权重均未公开。
- **测量边界：** 注意力收益基于文本与模拟用户折算而非真人受试者计时；API 价格情景不等同于真实账单；0.8.5 / `83d6ef8` 的静态源码核查不是对 0.8.0 评测的独立复现，本次未安装或调用远端模型。
- **机器人边界：** 研发流里的「默认直连真实目录」与异步返工不适用于物理真机操作或安全关键代码直推，须保留隔离分支与人工门禁。

## 关联页面

- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：如何把真正通过测试的交付与模型自报成功分开。
- [技能封装](../methods/agent-skill-packaging.md)：如何按需提供可重用的任务说明和执行约束。
- [Agent-first 软件工厂与 Harness Engineering](../concepts/agentic-software-factory-harness.md)：对比多工位交付流水线与面向人类注意力的单入口协调器设计。
- [RSI 纵深路线](../../roadmap/depth-rsi.md)：Stage 4 将 Harness 工程与效率门槛作为自改进之前的对照基线。

- [多 Agent 编码管理与认知把关](../concepts/coding-agent-orchestration-and-cognitive-oversight.md)：并行委托中的人类认知边界。
- [MiniMax-M4](./paper-minimax-m4.md)：主控模型底座。
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)：数字侧 Harness 工程对照。

## 参考来源

- [技术报告原文核对（arXiv:2612.13801v1）](../../sources/papers/minimax-code-technical-report.md)
- [官方源码与发布边界（83d6ef8）](../../sources/repos/minimax-code.md)
- [官方产品页](../../sources/sites/minimax-code.md)
- [公众号拆解：AI游民谢世杰（2026-12-24，共作者补充）](../../sources/blogs/wechat_ai_nomad_shijie_minimax_bunny_2026-12-24.md)

- [2026-12-10 公众号《MiniMax Bunny：注意力约束下的规模化智能》](../../sources/blogs/wechat_ai_youmin_shijie_minimax_bunny_2026-12-10.md)

## 推荐继续阅读

- [Bunny 官方文档（英文镜像）](https://code.minimax.io/docs/bunny/overview)：中文域名直连超时，已核对英文镜像。

- [MiniMax Code: Harness Engineering for Agent Efficiency（arXiv:2612.13801）](https://arxiv.org/abs/2612.13801)：完整 §3.5 表 6、§4 注意力模型与 §8.2 局限性。
- [官方架构说明](https://github.com/MiniMax-AI/minimax-code/blob/83d6ef8/docs/architecture.md)：区分 CLI/本地运行时（含 Bunny 预览）与未分发的桌面/云端服务。

---
type: entity
project_id: minimax-code
venue: "MiniMax Technical Report"
arxiv: "2612.13801"
status: complete
updated: 2026-12-30
tags: [paper, minimax, coding-agents, harness, agent-infrastructure]
code: https://github.com/MiniMax-AI/minimax-code
project: https://code.minimax.io/about
docs: https://code.minimax.io/docs/bunny/overview
summary: "MiniMax Code 将编码智能体的效率拆成 token 消耗、人类注意力和能力复用三个层面；其 Bunny 协调器以单主对话、10% M4 + 90% Flash 配模和 60% 异步软压缩降低多任务切换与执行成本。"
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-skill-packaging.md
  - ../concepts/coding-agent-orchestration-and-cognitive-oversight.md
  - ./paper-minimax-m4.md
sources:
  - ../../sources/papers/minimax-code-technical-report.md
  - ../../sources/repos/minimax-code.md
  - ../../sources/sites/minimax-code.md
  - ../../sources/blogs/wechat_ai_youmin_shijie_minimax_bunny_2026-12-10.md
original:
  - ../../sources/papers/minimax-code-technical-report.md
---

# MiniMax Code：面向智能体效率的执行框架工程 | MiniMax Code: Harness Engineering for Agent Efficiency

## 一句话定义

MiniMax Code 是编码智能体执行框架；技术报告（arXiv:2612.13801）把模型生成能力和框架的交付效率分开，在质量可比时衡量每单位 token、人工注意力或复用投入能交付多少工作，其中 **Bunny** 负责多任务并发时的注意力层协调。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PTC | Programmatic Tool Calling | 在程序侧组织多次工具调用，只把需要的结果送回模型 |
| MCP | Model Context Protocol | 外部工具接入协议，工具定义可按需加载 |
| CLI | Command-Line Interface | 终端交互和无界面执行入口 |
| ACP | Agent Client Protocol | 代理与编辑器等客户端对接的协议 |
| FIFO | First-In, First-Out | Bunny 多任务并发排队（上限 20 路）的出队顺序 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 稀宇科技（MiniMax） |
| 资料 | MiniMax Code 团队技术报告（arXiv:2612.13801，2026-12-08，非同行评审论文） |
| 核对版本 | 报告评测使用 0.8.0；公开源码核对快照 0.8.5（`328e8f7` 与 2026-12-18 主干 `83d6ef8`） |
| 代码许可 | 第一方默认 MIT；第三方组件保留各自许可 |

## 为什么重要

同一模型用不同工具表、缓存和验收流程完成任务时，评分相近不代表成本相近。更进一步，多任务并行时人类单核注意力不会随模型算力扩展。机器人研发中，这套方法适合离线代码、日志和仿真产物的多线研发工作流；它不是机器人策略或真机安全控制器。

## 核心原理

1. **Token 层。** 延迟加载工具定义，只给模型当前所需的接口；让一轮压缩周期内的静态前缀保持稳定；通过 PTC 避免把整段中间结果反复送回模型。原始 token、缓存读取和计价加权量分别统计。
2. **注意力层（Bunny 协调器）。** 由单一主对话汇集多条隔离任务线，通过**工具面硬限制**把协调与重执行物理分开（§4.1）：
   - **独占生命周期与工具屏蔽**：仅协调器持有任务生命周期工具（create/send/cancel/stop/summarize）与关闭权；浏览器、手机、桌面重工具从协调器工具面移除，只经 `send_to_user` 向人输出经校验载荷。
   - **约束账本与选择性打断**：每个事项空间维护共享 `AGENTS.md` 与跨压缩持久化的 ≤500-token 活跃约束账本；卡顿只记录状态不惊醒人；仅在 **login / payment / submission**（登录、付款、不可逆对外提交）三道高风险边界请求人工介入。
   - **非阻塞并发与独立复核**：每用户最多 **20 路**并发任务（FIFO 排队，等人工输入时释放并发槽）；主对话回合边界合并报告；超 4,000-token 的子任务回复截首尾 800-token 并附原文指针；独立复核直接从已存状态复制目标、验收标准与产物引用（`review_dispatch` / `assignment_claim_verdict`）。
3. **异步软压缩与原文检索（§3.5）。** 当主对话输入越过 $0.6 L_{\max}$ 时在后台异步压缩并无卡顿换页，不重写约束账本，同时保留按需回查更早原文的检索通道。
4. **复用层。** 用[技能封装](../methods/agent-skill-packaging.md)、插件和 Mini Apps 固化已验证的流程。复用价值必须扣除编写、维护和每轮上下文开销；报告对该层主要提供分析模型与案例。
5. **质量门槛。** 将失败一并纳入开销统计，并用[编码智能体验证闭环](../methods/coding-agent-verification-loops.md)中的独立验收思路理解门槛；置信区间跨零不自动证明等效或非劣效。

```mermaid
flowchart LR
  A["任务、预算与独立验收器"] --> B["工具按需加载与缓存复用"]
  B --> C["Bunny 协调器：单主对话 + 约束账本"]
  C --> D["隔离子会话执行（≤20 FIFO，M4/Flash 分工）"]
  D --> E["状态校验、独立复核与 0.6 Lmax 软压缩"]
  E --> F["以冻结验收器计量交付质量"]
  F --> G["质量合格后比较消耗与注意力"]
  F --> H["将已验证流程封装为可复用能力"]
  H --> B
```

## 评测与对比

### Token 层与八框架对照（§6.5 / 附录 D.2）

| 设置 | 作者报告 | 读数边界 |
|---|---|---|
| 同一个 M4 检查点，8 个执行框架，230 项任务（表 15） | MiniMax Code 57.59%，Claude Code 58.18%；每分配任务的原始候选 token 为 20.68M 对 48.23M，少 57.1% | MiniMax Code 快照仅完结 229 项；token 分母仍是分配的 230 项。不含裁判或非 M4 辅助模型；不是实际账单或速度。 |
| 追加完整回合（附录 D.2） | MiniMax Code 完结 230 项后为 57.75%，比 Claude Code 低 0.43 个百分点，配对 95% bootstrap 区间为 −3.47 至 +2.61 | 区间允许一定幅度的下降；不能据此宣称无条件质量等同。 |

### 注意力层八组基准（§4.3 表 9 / 表 26，24 题 × 16 条件 = 384 次运行）

采用模拟用户与跨越人机边界的文本/切换次数折算（Example A：读 300 tok/min、写 30 tok/min、切回恢复 5 s），并在 **45 组**速率参数网格检验稳健性：

| 对照（控制 → 候选） | $K=3$ 折算注意力比 | $K=5$ 折算注意力比 | 质量与切换读数 |
|---|---|---|---|
| G2 → G5（Flash 单窗 → Flash Bunny） | `0.352×` | `0.316×` | 45 组 100% `<1.0`；但求解 token 增至 `2.00×–2.27×` |
| G4 → G6（M4 单窗 → M4 Bunny） | `0.803×` | `0.667×` | 45 组 100% `<1.0`；`Write+sw` 由 14.50/9.75 min 降至 `0.00 min` |
| G4 → G7（M4 单窗 → Flash 主 + M4 高） | `0.600×` | `0.509×` | 45 组 100% `<1.0`；但约 90% token 仍落在昂贵 M4 上 |
| G3 → G8（M4 单窗 → 1M 同窗混塞） | **`2.055×`**（78,781 vs 35,927 tok） | **`0.364×`**（33,413 vs 88,191 tok） | 方向不稳定：$K=3$ 阅读暴涨；$K=5$ 强压缩后二元通过数从 `15/16` 跌至 `13/16` |

- 跨并发扩展：Bunny 的 $A_{K=5}/A_{K=3}$ 为 `0.893×–1.300×`，单窗对照 G2/G3 升至 `1.445×` / `2.392×`；6 个 Bunny 单元中 5 个 `Write+sw = 0.00 min`（单窗对照 `8.03–16.83 min`）。

### 主从模型配对（§4.4 表 10，111 题 × 4 轮）

公开 API 无折扣目录价基准 `M4 High + M4 Medium = 1.00×`（`12.87` 元/题，$Q=0.700$）：

| 协调器（~10% token）+ 执行者（~90% token） | 相对成本 | 元/题 | 均分 $Q$ |
|---|---|---|---|
| M4 Medium + DeepSeek-V4.1-Flash-1017 High | `0.23×` | 2.97 | 0.681 |
| M4 High + DeepSeek-V4.1-Flash-1017 High | `0.28×` | 3.63 | 0.688 |
| M4 Medium + M3.1-Flash High | `0.37×` | 4.73 | 0.676 |
| M4 High + M3.1-Flash High | `0.45×` | 5.73 | 0.689 |
| **反配**：DeepSeek-V4.1-Flash-1017 High + M4 High | **`1.08×`** | — | **0.654** |

- 反配中超 94% token 仍消耗在 M4 High 上，行为评分降至 `68.0`；说明「省钱不能省在 10% 的主控大脑上」。
- **两种互补工作区**：紧耦合单任务（$K=1$）直接用 [MiniMax-M4](./paper-minimax-m4.md) 单窗（避免协调层额外开销）；多任务可委派/异步工作流采用 `M4 + Flash` 组合。

### 异步软压缩与检索（§3.5 表 6，适配 BEAM 1M 子集）

- `0.95 L_max` 默认压缩（无检索）：主请求 `1.00×`，均分 `0.47`（`0.41–0.52`）。
- `0.6 L_max` 异步软压缩（开检索）：主请求 `0.74×`（含后台压缩总成本 **`0.77×`**，−23%），均分 **`0.65`**（`0.59–0.71`）。
- `0.6 L_max`（关检索）：同一回放轨迹均分跌回 **`0.47`**。报告标注该实验不可直比公开 BEAM 榜单。

### 公众号解读与英文报告的证据边界

2026-12-10 公众号文章《MiniMax Bunny：注意力约束下的规模化智能》（作者系报告署名作者之一谢世杰）除解读上述已核验结果外，还包含**未出现在 53 页英文 PDF 中**的团队复盘数据与示意公式，阅读时需与受控基准区分：

- 示意模型：$A = T + O$ 与排队论 $\rho / (1 - \rho)$（95% 忙碌度 → 19× 待审积压）。
- 团队内部统计（未见英文 PDF）：$K=1$ 单任务（63 题 × 189 次/臂）总 token 多花 `31%–41%`；344 题弱主控主动求助率 `22%`；三级套娃方案 `875 → 279` 行；自报平均仅覆盖 `9.4%` 动作、「必挑一错」改坏 7/8 题；早期 3,400+ 消息中位数 `488` 字 vs 同事 `46` 字；`~450` 字三层金字塔汇报将阅读负担压降 `78.6%`。

## 结论

**一句话总判：同模型比较先复核验收质量，再决定要省 token 还是省人脑注意力；多任务并发用强主控配弱执行，单任务直接单窗。**

1. 原始 token 降幅并不直接等于费用或延迟降幅。
2. 1M 大窗混塞多任务在低并发会放大首次阅读负担（`2.055×`），在高并发会因强压缩丢失任务质量（−2 题），不能替代会话隔离。
3. 协调器的经济性取决于 **90/10 角色不对称**：`M4 + Flash` 节省 55%–77%，反配 `Flash + M4` 反而更贵（`1.08×`）且掉分。
4. `0.6 L_max` 软压缩必须搭配按需原文检索，否则长程得分回落到 `0.47`。
5. 注意力节约仍基于模拟用户折算，需要真人秒表计时研究；对成功工作流做复用时，需把维护与上下文成本一并计入。

## 源码运行时序图

以下核对两条公开实现路径：原快照 `328e8f7` 的普通 `mcode exec` 单会话路径，以及 `83d6ef8` 中 Bunny 协调器工具守卫与派发/复核控制路径（不包含桌面端产品 UI 与远端 Apollo 策略服务）。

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

```mermaid
sequenceDiagram
  participant User as 开发者
  participant Bunny as bunny-composition.ts
  participant Guard as local-coordinator-tool-guard.ts
  participant Assign as local-assignment-tools.ts
  participant Comp as bunny-compaction-features.ts
  User->>Bunny: 在主对话提出多线目标
  Bunny->>Guard: 校验协调器工具白名单（屏蔽非授权重工具）
  Guard->>Assign: createAssignment 派发隔离任务（携带约束账本）
  Assign-->>Bunny: 返回任务报告与产物路径
  Bunny->>Assign: 必要时 review_dispatch 独立核验并 claimVerdict
  Bunny->>Comp: 越过压缩水位时异步摘要并更新账本/检索索引
  Bunny-->>User: 通过 send_to_user 汇报结果或请求三红线拍板
```

## 工程实践

比较两套研发型智能体时，固定模型检查点、任务、输入、截止条件及独立测试，分开记录验收率、全部尝试的 token、人工审批与返工时间。单线紧耦合任务直接用主模型单窗；多线异步任务才启用协调器 + 快执行者。先在隔离 worktree 和只读日志任务中验证，不给开发代理真机权限。

## 局限与风险

开放的是本地客户端、运行时（含 CLI、ACP、SDK 等）及 Bunny Coordinator Preview 核心模块，不代表模型权重、内部云执行器、桌面产品 UI/服务、Apollo 远端配置服务或评测全套已经开放。0.8.5 的静态源码核查不是对 0.8.0 评测的独立复现；公众号中 `code.minimax.cn` 文档链接在 2026-12-30 本机直连超时，已改核实 `.io` 英文镜像。本次未安装或调用远端模型。

## 关联页面

- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：如何把真正通过测试的交付与模型自报成功分开。
- [技能封装](../methods/agent-skill-packaging.md)：如何按需提供可重用的任务说明和执行约束。
- [多 Agent 编码管理与认知把关](../concepts/coding-agent-orchestration-and-cognitive-oversight.md)：并行委托中的人类认知边界与防「认知投降」实践。
- [MiniMax-M4](./paper-minimax-m4.md)：MiniMax Code 评测与 Bunny 推荐的主控模型底座。
- [智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)：数字侧 Harness 工程对照（不承担物理实时控制）。

## 参考来源

- [技术报告原文核对（arXiv:2612.13801）](../../sources/papers/minimax-code-technical-report.md)
- [官方源码与发布边界](../../sources/repos/minimax-code.md)
- [官方产品页与 Bunny 文档](../../sources/sites/minimax-code.md)
- [微信公众号解读《MiniMax Bunny：注意力约束下的规模化智能》](../../sources/blogs/wechat_ai_youmin_shijie_minimax_bunny_2026-12-10.md)

## 推荐继续阅读

- [arXiv:2612.13801 论文页面](https://arxiv.org/abs/2612.13801)：MiniMax Code 技术报告官方预印本入口。
- [Bunny 官方文档（英文镜像）](https://code.minimax.io/docs/bunny/overview)：AI Chief 的主对话、事项与审批交互概览。
- [官方架构说明](https://github.com/MiniMax-AI/minimax-code/blob/328e8f73de9aa993a94533d7f387b953cd0d0456/docs/architecture.md)：区分 CLI 中的本地运行时与未分发的产品服务。

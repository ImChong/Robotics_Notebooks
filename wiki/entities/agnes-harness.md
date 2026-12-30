---
type: entity
project_id: agnes-harness
code: https://github.com/AgnesAI-Labs/agnes-harness
project: https://www.agnes-ai.com/agnes-harness
docs: https://github.com/AgnesAI-Labs/agnes-harness/blob/main/docs/README.md
code_scope: "全仓 FDE agent runtime 本体（agnes.mjs、packages/{cli,sdk,host,loop-default,ai} 与 AgnesHub/MHS 插件体系）"
project_distinction: "Agnes Harness 软件运行时项目主实体；独立系统技术报告（账本语义与受治理 Playbook RSI 研究评估）见 paper-agnes-harness-rsi-technical-report。"
tags: [llm-agents, agent-infrastructure, open-source, device-integration, mcp, hardware]
status: complete
date: 2026-10-11
updated: 2026-12-30
related:
  - ../concepts/model-hardware-standard.md
  - ../concepts/llm-robotics-control-interfaces.md
  - ../concepts/safety-filter.md
  - ./muse-gadgets.md
  - ./agent-lightning.md
  - ./paper-agnes-harness-rsi-technical-report.md
  - ./paper-agnes-sys1-decision-model-technical-report.md
original:
  - ../../sources/repos/agnes-harness.md
sources:
  - ../../sources/repos/agnes-harness.md
  - ../../sources/papers/agnes_harness_technical_report_nov_2026.md
  - ../../sources/papers/agnes_sys1_decision_model_technical_report_2026.md
summary: "Agnes Harness（AGH）是 AgnesAI-Labs 开源的 FDE agent runtime：Web/CLI/SDK 共用会话，Agent Loop 负责工具执行、状态、记录与恢复，并通过插件、MCP、Skills 扩展；可选 AgnesHub/MHS 接入设备，但仍处 pre-alpha，且不替代设备侧实时控制与安全联锁。"
---

# Agnes Harness（AGH）

## 一句话定义

**Agnes Harness（AGH）** 是面向 Forward Deployed Engineering（FDE）的可插拔 agent runtime：把模型调用、工具、任务状态、跨端会话、人工审批与执行记录放进一个可复用的部署底座，并提供可选的物理设备接入路径。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AGH | Agnes Harness | 本项目；管理 agent 运行、扩展与部署记录 |
| FDE | Forward Deployed Engineering | 在客户现场集成系统并交付持续迭代软件的工程方式 |
| MCP | Model Context Protocol | AGH 支持的外部工具/服务连接方式之一 |
| MHS | Model Hardware Standard | AGH 自有设备协议；同名但不等同于 Anthropic / HHMI Janelia 的 MHS |
| MOS | Model Observation Standard | AGH 设备侧观测数据约定，如图像、地图与地点 |
| SDK | Software Development Kit | AGH 提供的共享后端客户端入口之一 |

## 为什么重要

AGH 的机器人相关性在 **系统集成与高层设备编排**，不在运动控制算法：它展示了如何把 Web/终端工作台、模型、工具、工作流状态和设备能力置于同一任务记录下。部署到不同客户或实验室时，差异可通过插件和 Skills 承载，避免把每个连接器都写进 agent 核心。

把设备工具纳入 agent 任务流也会放大软件执行错误的物理影响，因此它适合与 [LLM 机器人控制接口](../concepts/llm-robotics-control-interfaces.md) 和 [Safety Filter](../concepts/safety-filter.md) 一起阅读：agent 保持在任务级编排，实时运动闭环和安全停机仍归设备控制器。

## 核心结构

| 层 | 作用 | 当前状态 / 入口 |
|----|------|------------------|
| **Web / CLI / SDK** | 创建任务、查看结果、跨端续接同一会话 | README 标为开发预览可用；客户端共享后端 session |
| **App Server 与 Agent Loop** | 会话、任务提交、事件分发、审批路由；执行模型与工具调用、状态恢复 | 默认 loop 是可替换的 @agnes/loop-default 插件；Sys1 需另行启用 judgment 插件，Jev 为探索性集成 |
| **插件与 Skills** | backend tools/services、Web panels、hooks、MCP 与可复用任务方法 | 示例包括工具、前端面板和 full-stack plugin |
| **审批与 Trace** | 在支持的命令执行路径上等待用户批准，并记录模型调用、工具调用和审批过程 | 提供审计线索；不构成任意插件代码的隔离边界 |
| **AgnesHub / MHS** | 将设备状态、工具和观测接入任务流 | 可选插件；设备以 WebSocket 注册能力，MOS 表达观测数据 |

## 流程总览

下图概括 README 与架构指南描述的高层请求路径；具体模块边界以官方架构文档和当前源码为准。

```mermaid
flowchart TB
  client["Web / CLI / SDK"] --> server["App Server<br/>共享会话与审批路由"]
  server --> loop["Agent Loop<br/>Core、任务状态与恢复"]
  loop --> model["AI Provider<br/>模型请求"]
  loop --> tools["Plugins / Skills / MCP"]
  tools --> devices["AgnesHub / MHS<br/>可选设备能力"]
  loop --> trace["事件与 Trace 记录"]
```

AGH 是任务级协调层。即使任务目标由语言模型生成，设备驱动仍应在设备侧维护实时控制、互锁和急停；agent 任务取消不保证硬件已停止。

## 源码运行入口

当前官方 README 提供以下**源码构建**路径，需 Node.js 24.10+、pnpm 10.34.5，未在本次环境执行：

```bash
mise trust
mise install
mise exec -- node tools/toolchain/run.mjs install --frozen-lockfile
mise exec -- node tools/toolchain/run.mjs --filter @agnes/cli build:local
mise exec -- node agnes.mjs serve
```

根 `agnes.mjs` 将参数转给打包 CLI（`packages/cli/dist/local/agnes.mjs`）。插件内核之前的旧 home 不能自动迁移；Desktop 0.1.0 → 0.1.1 源码文档则声明两者使用同一 home layout 1 / data format 2，不能把早期清空环境的要求套到此次桌面升级。


## 设备协议：同名 MHS 的消歧

AGH 使用 **Agnes MHS（Model Hardware Standard）** 指代自己的设备协议：设备通过 WebSocket 连接 AgnesHub，注册状态、工具和数据源；MOS 表达设备观测。官方说明该协议独立于 MCP，也独立于厂商 SDK。

这与 [Anthropic / HHMI Janelia 的 MHS 概念页](../concepts/model-hardware-standard.md) **不是同一协议**。它们恰好共用 “Model Hardware Standard” 全称与 MHS 缩写，组织、接口描述和发布状态均不同；不要据此推断协议兼容、代码复用或标准关系。

## 2026-11 新技术报告与版本边界

- [AGH 系统及 Playbook RSI 技术报告](./paper-agnes-harness-rsi-technical-report.md)：账本/一次性许可/未知结果对账、快慢系统与仅配置数据的受治理自改进。仿真及 model+harness 成绩属于作者报告，**未证实现场机器人效果**。
- [Agnes Sys1 1.0 决策模型技术报告](./paper-agnes-sys1-decision-model-technical-report.md)：基于 Qwen3.5-9B 的请求内候选概率、分块双向 attention 与拟议 RMSNorm TTT；作者能力表 AA Composite 71.2，但**TTT 无实测增益**。
- AGH 系统技术报告以 Jev 为 DM 案例；当前 README 中 Sys1 为默认建议的 side model，`@agnes/judgment` 属可选插件且检测默认关闭，不能混写成同一组 benchmark 配置。
- 两份技术报告均已核对原始 PDF：AGH 系统 21 页和 Sys1 1.0 五页，并与官方 `REPORT.md` 对照；两篇来源归档均有原文通读记录，**不把任何一篇的团队指标称为独立复现**。

## 2026-12 桌面端发布与运行恢复

本次依据用户截图对应的原仓库主分支 [d683038](https://github.com/AgnesAI-Labs/agnes-harness/tree/d68303824397ab04b0070547f0d4cb546eb5b60a) 补充，而非重复建立项目节点。

| 口径 | 已确认状态（2026-12-30 中国时间） |
|---|---|
| 公开安装器 | [Desktop 0.1.0](https://github.com/AgnesAI-Labs/agnes-harness/releases/tag/v0.1.0-desktop.60c09e60b)，12 月 25 日 UTC 发布，Node 24.20.0、Electron 45.5.0；macOS arm64/x64、Windows x64 三个安装包 |
| 主分支源码 | 0.1.1 候选，包含自动更新、旧 daemon 恢复、macOS 签名/公证流水线与 Windows 图标、视觉反馈修正 |
| 发布界限 | 官方 release API 的 latest 仍为 0.1.0，desktop-v0.1.1 查询 404；不能把源码变更宣称为已经发版或已公证的安装器 |
| Node / npm | 源码固定 Node 24.20.0、pnpm 10.34.5，用户运行时 ≥24.10；@agnes/harness npm registry 查询 404 |
| upstream CI | d683038 的 CI · main 为 cancelled；Release Desktop run 为 success，不能以此替代公开 release 或完整端到端验证 |

**新增工程机制（源码与官方文档）：**

1. **签名升级：** 0.1.1 起客户端定时读取发布清单，先验证 Ed25519 签名、schema、语义化版本与严格来源 URL，再校验安装包的字节数和 SHA-256。源码默认首次检查 15 秒，之后每 6 小时；Linux 和源码构建手工更新。
2. **任务保护：** 用户确认安装后查询 daemon 活跃任务（running/waiting）；非零则阻塞，状态未知也阻塞，只有能确认 daemon 已停止的例外可继续。安装前重新验包、优雅停止后台；macOS 不可写目标转为手动安装，不盲目覆盖。旧运行时不匹配出现 E_DESKTOP_RUNTIME_MISMATCH 时由桌面交互请求用户确认停止旧服务，失败/取消不重启，成功只重试一次；这与自动更新的忙任务检查不同。
3. **发布签名与版本保留：** 0.1.0 macOS 包为临时签名、未公证，Windows 安装器未签名。0.1.1 的源码新增 Apple Developer ID 签名、公证与验证流程，但只有确认对应公开产物方可声明通过。0.1.0/0.1.1 共享 home layout 1/data format 2，旧插件内核之前的数据仍需分开；不要删除原数据来解决一般启动错误。
4. **桌面反馈：** Computer Use 的反馈在工具入口和模型推理期间续期（源码 100 ms heartbeat），显示交互窗口和虚拟指针，结束清理。不代表机器人控制频率，也不代表执行动作成功。Electron 桌面复用现有 Web 工作台、CLI、daemon、worker；本地默认端口 4182，背景任务可在退出桌面窗口后继续。
5. **会话级版本治理：** 新会话用审核的新插件版本，已有会话保留固定后端代码；MCP 和 Skills 作为会话过滤的动态资源。Core 只有获得受信端口的执行前拒绝证明才确定「未发生副作用」，超时、断连或部分持久化按未知处理，避免盲目重派同一写操作。Agent 任务取消与物理设备安全停机必须独立验收。

本次独立验证：获取 0.1.0 官方 SHA256SUMS.txt，三项安装器摘要与 Release API 一致；未下载约 726 MB 安装器，故不是二进制全量验签。固定源码 5 个纯 JS 模块语法检查通过，22 项独立合成/模拟断言通过，覆盖正确/篡改签名、未知 key、错误 tag、非可信来源、版本比较、文件长度和哈希、旧服务恢复成功/拒绝/失败。没有启动实际 daemon、运行安装器、构建完整框架或测试真实设备。

作者 README 所列 ALE 专业工作流成绩为 Agnes 2.5 Pro Beta + AGH 总通过率 21.7%、总分 42.7；榜单网页动态数据未读取到该行，故只归为 README 快照，不归因于单独 Harness，不是机器人成功率。

## 工程实践与安全边界

- **源码与桌面安装器可用，产品仍在预览期：** 项目自有代码采用 Apache-2.0；公开 Desktop 0.1.0 安装器，源码 main 为 0.1.1 候选。npm 公共包尚未发布，无生产支持承诺。
- **插件是可信进程内代码：** 安装插件前检查来源、版本、完整性摘要、能力 hash 和许可证。命令审批及 sandbox 约束适用于指定执行路径，不隔离普通 backend plugin。
- **物理安全必须落在设备层：** MHS 合规测试不等同于设备安全认证；保留设备控制器的实时闭环、互锁和急停，并针对断连、超时和 agent 取消单独验证。
- **平台支持要按目标机验证：** macOS 与 Linux 有维护检查，Windows 有安装器但尚未完成端到端验收；Linux 支持源码构建和 Web，原生 Computer Use 尚不支持 Linux。
- **接口可能变化：** pre-alpha API、配置和插件接口仍在演进，不宜按稳定依赖或生产升级路径处理。
- **外部 PR 受限：** README 当前称代码和文档 PR 限受邀内部开发者；公开 Issues 仍可提交问题和用例建议。

## 局限与风险

- AGH 是 FDE agent harness 与设备集成平台，不是 ROS 2 驱动集合、VLA、运动策略、实时总线或安全认证。
- 模型连接和工具插件能扩展软件能力，但不能自动带来物理接触推理、确定性延迟或硬件安全保证。
- 项目所称 MHS 是其自有接口，不要与 Anthropic/HHMI 同名 MHS 或 MCP 混为一谈。

## 源码运行时序图

下图取自既有核对版本的官方 `agnes.mjs`、`docs/develop/architecture.md` 与 `docs/develop/source-map.md` 确认的源模块层次，不冒充两份技术报告中的实验脚本。

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户
    participant CLI as agnes.mjs / Web
    participant SDK as packages/sdk
    participant D as daemon / worker
    participant H as packages/host
    participant L as packages/loop-default
    participant K as Core / core-ledger
    participant M as packages/ai
    participant T as 受控工具执行
    U->>CLI: 启动 serve 并输入任务
    CLI->>SDK: 创建或恢复会话
    SDK->>D: 请求与事件
    D->>H: 装配插件和能力
    H->>L: 默认 Loop 插件
    L->>K: 推进会话状态
    K->>M: 推理调用
    M-->>K: 工具调用意图
    K->>T: 授权后执行
    T-->>K: 结果或未知副作用
    K->>K: 账本记录和恢复
    K-->>D: 会话与 Trace
    D-->>SDK: 更新状态
    SDK-->>U: 结果或审批要求
```

未运行源码构建、GPU 评测或设备真机测试。本次复查新架构文档确认共享请求路径仍成立；细粒度插件实现仍以具体 commit 为准。

桌面更新执行路径（0.1.1 候选源码）：

```mermaid
sequenceDiagram
    autonumber
    participant D as Electron Desktop
    participant U as Updater Controller
    participant R as GitHub Releases
    participant W as Local CLI / daemon
    D->>U: 启动定时检查
    U->>R: 请求签名清单
    R-->>U: 清单与平台资源
    U->>U: Ed25519 验签与包完整性核验
    D->>U: 用户确认安装
    U->>W: 查询活跃任务
    alt 仍有任务或状态未知
        U-->>D: 阻塞升级
    else 确认空闲或已停止
        U->>U: 再次核验安装包
        U->>W: 停止工作台与 daemon
        U-->>D: 启动平台安装或提示错误
    end
```

依据 packages/desktop/src/updater/controller.mjs、manifest.mjs、downloader.mjs 和 main.mjs。macOS 不可写场景转手动，安装失败可恢复工作台；这不是实际安装测试。



## 关联页面

- [AGH 2026-11 技术报告](./paper-agnes-harness-rsi-technical-report.md)
- [Sys1 1.0 决策模型报告](./paper-agnes-sys1-decision-model-technical-report.md)

- [Model Hardware Standard（Anthropic / HHMI Janelia）](../concepts/model-hardware-standard.md) — 与 AGH 同名但彼此独立的协议概念
- [LLM 机器人控制接口](../concepts/llm-robotics-control-interfaces.md) — agent 的抽象层级及控制边界
- [Safety Filter](../concepts/safety-filter.md) — 物理动作的约束与安全层
- [Muse Gadgets](./muse-gadgets.md) — 语言助手经边缘 SDK 访问设备的开源案例
- [Agent Lightning](./agent-lightning.md) — 真实 agent harness 的轨迹采集与 RL 训练设施

- [智能体规划与反馈执行](../methods/agent-planning-feedback.md)：了解技能被调用时的任务流程与反馈。
- [智能体技能封装](../methods/agent-skill-packaging.md)：了解任务指引、可复用资源与边界。

## 参考来源

- [AGH 技术报告摘要来源](../../sources/papers/agnes_harness_technical_report_nov_2026.md)
- [Sys1 模型技术报告摘要来源](../../sources/papers/agnes_sys1_decision_model_technical_report_2026.md)

- [Agnes Harness 仓库与 README 摘录](../../sources/repos/agnes-harness.md)
- 源码核对（2026-11-02）：AgnesAI-Labs/agnes-harness@2bfde24（默认分支 HEAD），读过 agnes.mjs、docs/develop/source-map.md、packages/cli/src/boot/local.ts（局部）、packages/sdk/src/submit.ts（局部）、packages/protocol/src/methods.ts（局部）、packages/daemon-rpc/src/local/methods/agnes.ts（局部）、packages/daemon-rpc/src/local/follow-up-runner.ts（局部）、packages/core/src/step/session.ts（局部）、packages/core/src/execution/turn/inference.ts（局部）、packages/core/src/execution/model-execution.ts（局部）；时序图依据以上文件，未运行代码。

## 推荐继续阅读

- [Agnes Harness 官方仓库](https://github.com/AgnesAI-Labs/agnes-harness)
- [官方发布页](https://github.com/AgnesAI-Labs/agnes-harness/releases) · [桌面更新文档](https://github.com/AgnesAI-Labs/agnes-harness/blob/main/docs/guide/install.md#desktop)
- [架构指南](https://github.com/AgnesAI-Labs/agnes-harness/blob/main/docs/develop/architecture.md)
- [安全与信任指南](https://github.com/AgnesAI-Labs/agnes-harness/blob/main/docs/guide/security.md)
- [MHS 与设备指南](https://github.com/AgnesAI-Labs/agnes-harness/blob/main/docs/guide/mhs.md)

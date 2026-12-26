---
type: entity
project_id: unity-codex-astra-games
code: https://github.com/akhilm2223/unity-codex-astra-games
tags: [unity, coding-agents, skills, mcp, software-engineering, simulation, verification]
status: complete
updated: 2026-12-26
summary: "独立 MIT 工具包把 Codex 的文件编辑与 Coplay Unity MCP 的编辑器工具结合，提供 12 个流程技能和 4 个 C# 辅助工具，强调最小可玩原型、编译门禁、同起点成功与失败对照及实际构建验收；不是 Unity 或 OpenAI 官方产品。"
original: ../../sources/repos/unity-codex-astra-games.md
sources:
  - ../../sources/repos/unity-codex-astra-games.md
related:
  - ./unity-engine.md
  - ./astra-games.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-skill-packaging.md
  - ../concepts/agentic-coding-software-fundamentals.md
---

# Unity Codex Astra Games：编辑器工具与验证闭环

## 一句话定义

Akhil Mattaparthi 的社区 MIT 工具包，以可读技能、项目规则和小型 C# 工具将 Codex 辅助开发接入 Unity 6 编辑器；核心价值不是一次生成游戏，而是让 Agent 能实施、观察、比较和回归测试每项功能。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MCP | Model Context Protocol | 外部编辑器工具接口 |
| URP | Universal Render Pipeline | Unity 渲染管线 |
| GDD | Game Design Document | 游戏设计与验收范围 |
| 3C | Character, Controls, Camera | 角色、控制和相机 |
| FPS | Frames Per Second | 画面帧率，区别物理步频 |
| CCD | Continuous Collision Detection | 连续碰撞检测 |
| CI | Continuous Integration | 构建、静态检查和测试 |

## 为什么重要

机器人仿真、数字孪生与交互教学同样会出现“编译成功却没有实际发生动作”“画面正常但碰撞体或输入不正确”。该工具包的分阶段验收、事件对齐和故障复现实验可作为研发 harness 的参考。引擎插件只负责编辑器操作，不能替代实时机器人控制、动力学标定或安全协议。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Akhil Mattaparthi，独立项目 |
| 版本 | [d72e5d2](https://github.com/akhilm2223/unity-codex-astra-games/tree/d72e5d21433dff34999c459a5c587ad999ce5364)，插件 0.3.0 |
| 公开 | 12 Skill、4 C#、项目配置及参考手册，MIT |
| 依赖 | Unity 6、Codex CLI、Coplay Unity MCP（本地 HTTP）、uv；Web 验收可另加 Playwright MCP |
| 模型 | 作者以 GPT-6.3 Astra 为示例；使用权与版本以实际 Codex 宿主为准，不是模型权重 |
| 示例 | [Sportacle](https://livewebtennis.com/) 网页摄像头网球/板球；仓库不含游戏源码或资产 |

## 核心原理

```mermaid
flowchart TD
    U["人：一个玩法与验收条件"] --> D["director：症状翻译与技能选择"]
    D --> P["保留基线，灰盒验证"]
    P --> F["Codex：修改本地 C# 与配置"]
    F --> M["Coplay Unity MCP：场景、组件、控制台与截图"]
    M --> G["编译门禁"]
    G -->|通过| T["Play mode：成功、故意失败、恢复"]
    G -->|失败| F
    T -->|存在差异| P
    T -->|验收通过| B["BuildAll：实际构建"]
    B --> W["独立运行与浏览器布局验收"]
    W --> H["人类试玩与可回滚版本"]
```

### 12 项技能

| 职责 | 技能 | 验收要点 |
|---|---|---|
| 编排 | gamedev-director | 自然语言症状映射技术术语与最小诊断；按需加载十份手册中的相关一两份 |
| 连接 | unity-connect-check | MCP、实际编辑器版本、场景、console、截图 |
| 范围 | first-game-coach | 一页 DESIGN.md、单一机制与可重试回路 |
| 原生工具 | unity-use-the-engine | 复用 Input System、Cinemachine、NavMesh、URP、ScriptableObjects 等 |
| 实现 | unity-feature | 单功能、文件和组件计划、编译、正/负输入与回归 |
| 门禁 | unity-compile-gate | 等待编译结束、错误、未完成脚本和已有测试 |
| 证据 | unity-playtest-eyes | Probe 记录帧时、错误与截图，另需实际输入 |
| 回归 | unity-regression-check | 同起点同输入、找到第一处差异，比较失败和恢复 |
| 表现 | game-feel-pass | 单独调整短停顿、相机、慢动作等 |
| 构建 | unity-build-ship | 检查模块、场景列表、构建输出与退出码 |
| 浏览器 | unity-web-check | 冷启动、console、桌面与横竖屏、实际输入 |
| 导入资产 | unity-asset-store | 已下载资产、覆盖风险、材质/尺度/碰撞/许可 |

director 是提示和路由工作流，非自行实现的自动多 Agent 调度器。参考文档涉及多个实际工程问题中的六类共性：输入延迟、物理时钟、贴地动画、渲染管线、性能采样和验收证据。其经验参数并非普适控制律。

## 工程实践：实际源码运行逻辑

| 工具 / 核心入口 | 真实输入与输出 | 需要注意 |
|---|---|---|
| [PlaytestProbe](https://github.com/akhilm2223/unity-codex-astra-games/blob/d72e5d21433dff34999c459a5c587ad999ce5364/skills/unity-playtest-eyes/PlaytestProbe.cs) | Awake 选择 editor 或 CLI；Update 采集 unscaledDeltaTime；Run 截图，Write 输出 JSON，包含 avgFps、p95FrameMs、errors、firstErrors、screenshots | 默认30秒、5/50/98%附近截图；超过30个样本时丢弃前30个；截图本身可能造成抖动，没有主动测试输入或成功判定 |
| [FeelKit](https://github.com/akhilm2223/unity-codex-astra-games/blob/d72e5d21433dff34999c459a5c587ad999ce5364/skills/game-feel-pass/FeelKit.cs) | Impact(speed, weight) 短暂停/衰减相机抖动；SlowMo 以 unscaled time 平滑恢复时间尺度与固定步长 | 短停顿默认8–24ms，冲击阈值8；只是游戏表现，不能移植成真实控制回路参数；实际字段非 ScriptableObject |
| [BuildAll](https://github.com/akhilm2223/unity-codex-astra-games/blob/d72e5d21433dff34999c459a5c587ad999ce5364/skills/unity-build-ship/BuildAll.cs) | 读取启用场景，检查平台模块，BuildPipeline.BuildPlayer，打印错误/警告/大小/时间 | Windows/Web/Android/macOS，批处理退出0/1/2；没有 iOS 方法 |
| [AssetIntake](https://github.com/akhilm2223/unity-codex-astra-games/blob/d72e5d21433dff34999c459a5c587ad999ce5364/skills/unity-asset-store/AssetIntake.cs) | 本地 gzip/tar package 路径，项目覆盖检查，导入事件与快照，报告材质并简单转为 URP/Lit | 未购买下载、不支持自定义 shader 自动转换；现有 Assets 覆盖只警告，不能当作事务安全保证 |

```mermaid
sequenceDiagram
    participant E as Unity Editor 或独立构建
    participant P as PlaytestProbe
    participant F as 文件系统
    E->>P: Awake 读取运行参数
    loop 每个 Update
        E->>P: unscaledDeltaTime 与 log event
        P->>P: 收集帧间隔和错误
    end
    P->>E: 定时请求截图
    E->>F: 帧末写入截图
    P->>P: 丢弃预热样本，排序与统计
    P->>F: report.json
    Note over E,F: 截图列表不证明输入或玩法成功
```

### 可迁移到机器人项目的最小实验

以仿真机械臂的抓取演示为例：固定初始状态、输入与随机种子，分别运行正确抓取、故意偏离、复位后重试。独立记录物理 tick、传感器时间戳、接触、任务计分及画面；若画面正常但物理判据未通过，就不能认定策略成功。检查帧时 p95 之外的 p99 和极端阻塞，并将真实硬件端到端延迟单独测量；渲染帧率不等于控制频率。以上是本库工程类比，不是作者机器人实验。

## 局限与风险

- 作者自报四工具在 Unity 6000.7.0f1 Windows 环境编译和运行零错误零警告，probe 产出记录及截图；本仓未包含完整 Unity 工程、CI 自动测试、模型评测或可运行游戏源码，本次未实机运行。
- Web viewport 不等于真实手机性能，摄像头真实输入和端到端延迟必须另测；截图不能证明交互因果。
- 作者官网有免费网页摄像头网球/板球入口，个人 GitHub bio 自报 80,000+ 玩家（截至核验日）；未独立审计人数，未查到近十万及 Astra Games 提交的一手确认。README 明确早期 Unity 板球移植与网球例子先于 Codex 版。
- MCP 与 Unity 插件、第三方资产和模型服务须单独检查授权和版本；本次不安装、执行或上传任何素材。

## 关联页面

- [Unity Engine](unity-engine.md) — 游戏与视觉仿真编辑器宿主。
- [Astra Games](astra-games.md) — 社区作品目录，不能替代源码或模型基准。
- [Coding Agent Verification Loops](../methods/coding-agent-verification-loops.md) — 同起点正负样本与运行证据。
- [Agent Skill Packaging](../methods/agent-skill-packaging.md) — 可复用技能、配置和宿主接口分层。
- [Agentic Coding 软件工程基础](../concepts/agentic-coding-software-fundamentals.md) — 保留版本、验收及人工判断。

## 参考来源

- [固定版本 README、技能、代码及作者资料核查](../../sources/repos/unity-codex-astra-games.md)

## 推荐继续阅读

- [GAME.md 指南](https://github.com/akhilm2223/unity-codex-astra-games/blob/d72e5d21433dff34999c459a5c587ad999ce5364/GAME.md)
- [Unity regression field guide](https://github.com/akhilm2223/unity-codex-astra-games/blob/d72e5d21433dff34999c459a5c587ad999ce5364/skills/unity-regression-check/references/field-guide.md)

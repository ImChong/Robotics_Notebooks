---
type: entity
tags: [repo, hku, coding-agents, game-based-learning, agent-environment, reinforcement-learning]
status: complete
updated: 2026-12-13
project_id: hkuds-game-anything
project: https://agx.cool/
code: https://github.com/HKUDS/Game-Anything
repository_owner: HKUDS
summary: "HKUDS Game-Anything 用编程智能体把学习目标做成规则可检验的浏览器游戏。玩家在 GameHub 玩，策略可以通过同一游戏规则的无界面接口训练与评测；AGX 另提供在线竞技平台。"
original:
  - ../../sources/repos/hkuds-game-anything.md
sources:
  - ../../sources/repos/hkuds-game-anything.md
related:
  - ./whitetowerai-ohmygame.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/reinforcement-learning.md
  - ./cli-anything.md
---

# Game-Anything: Play Games. Learn Anything · 用可玩的规则学习知识

## 一句话定义

Game-Anything 是香港大学 HKUDS 公开的游戏制作框架：编程智能体把学习目标写成游戏规则和浏览器交互；玩家玩游戏，策略程序也能通过接口在相同规则下试错。**制作游戏的编程智能体**与**在游戏里行动的策略**是不同角色。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| API | Application Programming Interface | 策略读取观察、提交动作并获得回报的接口 |
| CLI | Command-Line Interface | `ga` 的制作、预览、核验和评测入口 |
| RL | Reinforcement Learning | 用游戏状态、动作与回报训练策略 |

## 为什么重要

- **知识在规则里，不在题目提示里。** 以 Big-O Warehouse 为例，排序卡运行算法，键比较次数会消耗电量，有序、逆序或重复键的载荷可能适合不同策略。电量是游戏规则，不是仓储机器人的能耗模型。
- **同一个机制可以被人玩、被程序测。** 浏览器有界面、动画和输入；无界面评测复用该示例的规则与内核。共享规则不代表网页玩家和策略获得相同观察，也不代表所有游戏都使用完全相同的接口配置。
- **GameHub 与 AGX 不是同一个工作模式。** GameHub 是项目自己的游戏目录，玩家直接试玩已发布游戏；[AGX](https://agx.cool/) 是官方链接的在线竞技平台，README 将其描述为由策略参赛。网站入口不等于完整在线服务的源码或部署说明。

## 核心原理

```mermaid
flowchart LR
  A[确定学习目标] --> B[把知识写成影响输赢的规则]
  B --> C[选模板并制作可玩版本]
  C --> D[真人试玩与规则核验]
  D -->|修改规则或交互| C
  D --> E[发布到游戏目录]
  C --> F[声明观察 动作与任务划分]
  F --> G[训练策略并在留出任务验证]
```

制作端可把需求保存在 `requirements.json`、把领域规则及出处保存在 `design/knowledge.json`；`ga verify` 核验可运行性、上手、表现、玩法、规则一致性及训练接口等，部分检查依赖声明、配置和证据，不是教学效果的自动证明。

## 源码运行时序图

以固定提交的 **Big-O Warehouse** 为例，左侧浏览器分支与右侧无界面分支各自启动，不是将网页点击转发给训练进程。

```mermaid
sequenceDiagram
  autonumber
  participant C as ga CLI
  participant B as 浏览器与 main.js
  participant E as env-runtime.mjs
  participant K as GAKernel
  participant R as GAME_RULES
  alt 浏览器试玩
    C->>B: serve 预览 game/index.html
    B->>K: 构造内核并按种子 reset
    B->>K: 玩家选卡后提交动作 ID
    K->>R: apply 更新电量与货运状态
    K-->>B: step 事件驱动界面反馈
  else 无界面评测
    C->>E: env 由 loadEnv 装载内核和规则
    E->>K: reset 指定任务种子与难度
    E->>K: 校验动作并推进状态
    K->>R: apply 执行相同排序规则
    R-->>E: 观察 回报与终局核验
    E-->>C: 返回本轮状态与结果
  end
```

## 工程实践

1. **先核对一个规则。** 固定同一批 Big-O Warehouse 载荷，挑两张算法卡，比较程序记录的键比较成本和车辆交付情况。不要用浏览器渲染帧率替代规则计算量。
2. **再核对策略。** 记录代码版本、公开观察、合法动作、难度、同批任务种子和失败原因。示例明确划分训练种子 `100000–199999`、留出种子 `400000–499999`；终局核验返回成功及已送货车、电量和已花电量等指标。不要混用试玩成绩与留出结果。
3. **区分评测口径。** README 的 Q-learning 例子是仓内小型市场任务，不是 Big-O Warehouse 或 16 个首发游戏的平均：作者报告训练 1,536 局后在 64 个未见关卡上的胜率为 89%，随机基线约 3%，每个训练量做五次训练。本次未复跑。

## 局限与风险

- 固定源码的 `MIT` 许可适用于项目自身；捆绑组件、字体与媒体素材要按第三方声明逐项处理。
- 示例是教育游戏与策略评测环境，不能据此声称游戏提升了真实学习成绩，或策略能部署到机器人。官方站仅确认入口，未登录、参赛或调用外部生成服务。
- 与 AetherLabsAI 的同名 **GameAnything** 不同。本页只记录 HKUDS 仓库与其官方链接的 AGX，不把另一项目的论文或实验归给本站。

## 关联页面

- [OhMyGame](./whitetowerai-ohmygame.md)：面向游戏制作、素材和试玩迭代的桌面工作台，不是同一个游戏化学习框架。

- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)：对照真人反馈、自动检查与可追溯的运行证据。
- [强化学习](../methods/reinforcement-learning.md)：对照观察、动作、奖励及独立评测。
- [CLI-Anything](./cli-anything.md)：同组织的不同项目，面向软件命令接口生成，不是 Game-Anything 游戏工具链。

## 参考来源

- [官方源码与仓储排序示例核对](../../sources/repos/hkuds-game-anything.md)
- [项目仓库](https://github.com/HKUDS/Game-Anything) · [AGX 官网](https://agx.cool/) · [GameHub](https://agx.cool/#/gamehub)

## 推荐继续阅读

- [Big-O Warehouse 浏览器版](https://sorter.gameanything.cc/game/index.html?lang=en)：体验键比较计数与货物分布之间的关系。
- [GameHub 提交与发布机制](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/gamehub/README.md)：区分社区目录与在线竞技。

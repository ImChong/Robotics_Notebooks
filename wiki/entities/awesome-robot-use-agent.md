---
type: entity
project_id: awesome-robot-use-agent
tags: [repo, robot-use-agent]
status: complete
updated: 2026-12-29
summary: "按执行、演进与动作接口三轴组织 RUA 论文、软件、基准和演示，从静态策展网站导航至原始资料。"
project: https://kairunwen.github.io/Awesome-Robot-Use-Agent/
code: https://github.com/kairunwen/Awesome-Robot-Use-Agent
repository_owner: kairunwen
original: ../../sources/repos/awesome-robot-use-agent.md
sources:
  - ../../sources/repos/awesome-robot-use-agent.md
  - ../../sources/sites/awesome-robot-use-agent.md
related:
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-skill-packaging.md
  - ./awesome-rua-paper.md
  - ../overview/robot-use-agent-december-2026-map.md
---

# Awesome Robot Use Agent：RUA 资源索引 | Awesome Robot Use Agent

## 一句话定义

Kairun Wen 维护的 Robot-Use Agent 策展目录将论文、独立工具、基准与演示组织成可检索网站；按执行、演进和接口三轴定位工作，再返回各工作的一手来源。固定核对版本为 [66ce082](https://github.com/kairunwen/Awesome-Robot-Use-Agent/tree/66ce082199484e829279a7beb212ed72f35e5cba)。

## 英文缩写速查

| 缩写 | 英文全称 | 本页语境 |
|---|---|---|
| RUA | Robot-Use Agent | 依据任务与反馈调度机器人的智能体 |
| API | Application Programming Interface | 可调用的机器人感知、规划或控制接口 |
| VLA | Vision-Language-Action | 可作为下游技能调用的视觉语言动作模型 |
| MCP | Model Context Protocol | 智能体工具接入的一种协议 |

## 为什么重要

同样是「用大模型控制机器人」，可能是离线生成控制器、在线生成代码、实时调用技能，或边执行边学习。目录的三轴交叉标签避免仅凭模型名字判断系统能力；区分论文配套代码与独立 harness，也能减少把同一项目重复计入不同列表的情况。

## 核心原理

| 找什么 | 目录标签 |
|---|---|
| Agent 如何执行 | Build-Time（离线构建）、Open-Loop（开环）、Closed-Loop（反馈闭环）、Governed（显式保护与恢复） |
| 跨回合如何变化 | Static（跨回合冻结）、Adapted（固定后训练、记忆或人类修改）、Self-Evolving（自主修改并回归校验） |
| 如何给动作 | Code & APIs、Callable Policies、Direct Commands、Hybrid |
| 软件或证据类型 | 独立 runtime/harness、技能/桥接、仿真与数据、评测工具、控制原语；基准与社区演示另列 |

以上分类是维护者的策展口径，而非统一测评后的模型分组。

```mermaid
flowchart LR
  R["README：资源及主链接"] --> P["构建解析器"]
  D["social-demos.md：原始演示索引"] --> P
  M["details.json：补充证据；metadata.json：标签与来源"] --> P
  P --> W["静态目录：分区、标签、搜索与排序"]
  W --> E["按执行、演进、接口筛选候选"]
  E --> V["逐项打开论文、代码、数据与评测规则验证"]
```

## 源码运行时序图

构建入口为 [website/build.py](https://github.com/kairunwen/Awesome-Robot-Use-Agent/blob/66ce082199484e829279a7beb212ed72f35e5cba/website/build.py)，客户端交互为 [website/app.js](https://github.com/kairunwen/Awesome-Robot-Use-Agent/blob/66ce082199484e829279a7beb212ed72f35e5cba/website/app.js)；正常构建使用版本化元数据、详情与预览，指标刷新另由 Pages 工作流触发。

```mermaid
sequenceDiagram
  participant M as 本地维护者
  participant B as build.py
  participant S as load_source 与 read_readme
  participant D as 原始目录及元数据
  participant W as 静态 dist
  participant U as 浏览器 app.js
  M->>B: python3 website/build.py
  B->>S: 合并演示文档并解析 README
  S->>D: 取详情、行标签和链接
  D-->>S: 结构化资源
  S-->>B: DOM 与条目
  B->>D: 读取 metadata 与 previews
  B->>W: 输出目录 HTML、资源与指标快照
  U->>W: 加载页面与索引
  Note over U,W: 浏览器筛选、独立排序；不执行机器人
```

## 评测／核对结果

本地构建固定提交生成 **848** 个目录条目：479 项论文（18 综述、461 方法）、140 基准、122 独立开源资源、64 演示、14 文章、8 学习资源、9 博客和 12 相关链接。页面带 Code 标记 464 项、Data 标记 95 项；这些标记来自链接识别，不表示成功安装或数据已下载。官方本地 unittest 19 项全部通过，未执行机器人评测。

## 与其他工作对比

[Awesome RUA Papers](awesome-rua-paper.md) 以 YAML 为可审核条目，生成 SQLite／结构化导出，更适合批量检索与本地筛选；本页项目重在由三轴分类、图文缩略与细节来源快速探索。两者条目数量口径不同，不能相加充当不同研究成果的数目。

## 工程实践

1. 用三轴确定动作边界与跨回合是否更新，再核查 paper、project、code、data、models 各入口。
2. 只有基准规则、固定版本、任务定义、观测/动作预算、时钟及失败判据相同，才能横向比较成功率。
3. 对选中的工作记录 arXiv/DOI 或稳定官方入口，回到源码与作者原文逐项验证；本目录不自动替本知识库完成深读。

## 局限与风险

- MIT 许可覆盖仓库代码，第三方内容另有许可。网页将展示星标、引用等异源快照，可能过时；缺失、网络失败或术语标签与可运行能力不能画等号。
- 官方 GitHub Pages 可访问，本次实际完成本地构建和官方 Python tests，不刷新指标、不做完整浏览器交互、不开动硬件，不等价于复现所索引项目。
- 不用在线热度或索引入选作为机器人能力排名；不递归导入其全部外链项目。

## 结论

以三轴定位候选系统，再查原始评测边界，是从 RUA 策展目录进入研究复现的有效用途；目录自身不是一个端到端评测套件。

## 关联页面

- [RUA 概念](../concepts/robot-use-agent.md)
- [机器人智能体外壳](../methods/robot-agent-harness.md)
- [智能体技能打包](../methods/agent-skill-packaging.md)
- [Awesome RUA Papers](awesome-rua-paper.md)
- [RUA 项目地图](../overview/robot-use-agent-december-2026-map.md)

## 参考来源

- [官方仓库：固定版本](https://github.com/kairunwen/Awesome-Robot-Use-Agent/tree/66ce082199484e829279a7beb212ed72f35e5cba)
- [官方网站](https://kairunwen.github.io/Awesome-Robot-Use-Agent/)
- [仓库核对记录](../../sources/repos/awesome-robot-use-agent.md)
- [网站核对记录](../../sources/sites/awesome-robot-use-agent.md)

## 推荐继续阅读

先看[官方分类索引](https://kairunwen.github.io/Awesome-Robot-Use-Agent/#papers)，再回到[智能体机器人纵深路线](../../roadmap/depth-agentic-robotics.md)比较各路线。

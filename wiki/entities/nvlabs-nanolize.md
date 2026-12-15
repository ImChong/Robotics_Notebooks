---
type: entity
project_id: nvlabs-nanolize
project: https://nvlabs.github.io/nanolize/
code: https://github.com/NVlabs/nanolize
repository_owner: NVlabs
tags: [repo, coding-agent, code-rewrite, mcp]
status: complete
updated: 2026-12-15
original:
  - ../../sources/repos/nvlabs-nanolize.md
sources:
  - ../../sources/repos/nvlabs-nanolize.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/agent-tool-use-interface.md
summary: "NVIDIA Research 的 nanolize 是编码智能体编排框架，先冻结原仓库的行为检查，再把选定功能重写成更小的仓库。"
---

# nanolize：以冻结行为检查约束仓库重写 | Nanolize Code with Agents

## 一句话定义

nanolize 先确定要保留的能力和公开接口，再让编码智能体在独立工作区重写实现，以原仓库的已冻结检查验收候选。它不是新模型，也不是删注释或压缩文件的工具。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| MCP | Model Context Protocol | 编码智能体调用编排工具的接口 |
| API | Application Programming Interface | 调用方依赖、需写进验收契约的接口 |

## 为什么重要

一个仓库变小，不代表现有脚本还能跑。先确定要保留什么、在旧仓库上建立可复现的基线，可以把「代码更短」和「既有行为仍然成立」分开验收。

## 核心机制

选定能力及依赖后，测试设计角色只基于原仓库设计或补强检查。实现角色根据行为规格重写，不直接看测试文件；控制器根据状态编排各环节，检查由程序执行，失败再反馈给下一轮候选。报告区分全部功能与选定范围。

```mermaid
flowchart LR
    A["原仓库与能力范围"] --> B["原实现上运行并冻结行为检查"]
    A --> C["按规格重写候选"]
    B --> D["对照基线验收"]
    C --> D
    D -->|"未通过"| C
    D -->|"通过"| E["交付候选与报告"]
```

## 工程实践

机器人软件可先在**离线**工具上试，例如日志转码或标注转换。先明确旧文件读写、字段单位、报错和命令行兼容范围。工具通过检查不代表行为全等；部署前再用真实的历史样本做独立回归。下面是从插件启动到冻结与交付的源码主线，省略控制器可选分支，并非固定流水线。

```mermaid
sequenceDiagram
    participant H as 编码智能体
    participant S as nanolize MCP
    participant F as 原仓库与契约
    participant V as 候选验收
    H->>S: 通过插件启动 MCP
    S->>F: 捕获基线并调用 seal_contract
    F-->>S: 冻结当前检查和原实现结果
    H->>S: 提交重写候选
    S->>V: 检查候选、对照基线并汇总验收
    V-->>S: 通过或保留失败证据
    S-->>H: 交付结果或继续修订
```

## 局限

作者的技术报告中，9 个 Python 仓库全量重写平均减少 45.3% 的代码与配置 token，通过 715 项冻结检查；另外 14 个跨语言仓库平均减少 58.8%，通过 603 项。后一组含选定功能的重写，计量口径也不同。Detectron2 的代码理解任务另报告智能体用量下降 36.5%，不是所有仓库的运行时成本。通过 1,318 项检查不是对未覆盖行为的等价证明，也不证明性能、实时性或安全性。本次未运行代理改写。

## 关联页面

- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：先明确验收证据，再迭代实现。
- [智能体工具接口](../methods/agent-tool-use-interface.md)：编排工具可调用，不等于获准改写或发布项目。

## 参考来源

- [NVIDIA 官方仓库](https://github.com/NVlabs/nanolize) · [项目页](https://nvlabs.github.io/nanolize/) · [技术报告](https://arxiv.org/abs/2612.10354) · [核查归档](../../sources/repos/nvlabs-nanolize.md)

## 推荐继续阅读

先看技术报告的角色分工与两组评测，再对照官方仓库的验收实现。

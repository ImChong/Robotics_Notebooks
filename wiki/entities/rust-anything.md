---
type: entity
tags: [repo, tooling, software-engineering, rust, regression-testing]
status: complete
updated: 2026-12-12
project_id: rust-anything
project: https://rustanything.ai/
code: https://github.com/erkamyaman/rust-anything
repository_owner: erkamyaman
summary: "Rust Anything 用旧实现的录制样本检查编码智能体编写的 Rust 移植，支持按单元替换和回退。"
sources:
  - ../../sources/repos/rust-anything.md
original:
  - ../../sources/repos/rust-anything.md
related:
  - ../methods/coding-agent-verification-loops.md
  - ../methods/robot-software-integration.md
  - keploy.md
---

# Rust Anything: Behavior-Checked Rust Migration · 基于差分回放的 Rust 渐进迁移

## 一句话定义

编码智能体写 Rust，Rust Anything 负责从原实现采样、回放并报告差异。先替换一个可隔离的单元，确认记录中的输入仍得到预期输出和错误，再决定是否启用新实现。它不是自动翻译器。

## 英文缩写速查

| 缩写 | 英文全称 | 在这里指什么 |
| --- | --- | --- |
| CLI | Command-Line Interface | 运行迁移和验证的命令行入口 |
| FFI | Foreign Function Interface | 原语言和 Rust 交换数据、调用函数的边界 |
| MCP | Model Context Protocol | 编码智能体接入工具的接口 |
| CI | Continuous Integration | 为每个版本重复执行回归与质量检查 |

## 为什么重要

把 Python 写的机器人日志转换器移到 Rust，不只要看它能不能编译。还要核对字节序、单位、时间戳以及坏输入的错误契约，再测连同跨语言调用在内的实际吞吐。迁移前的输出可以作为参考，但旧实现本身也可能有错误，不能把录制结果当成规格。

## 核心原理

- **按单元迁移。** `analyze` 给出静态迁移候选，`profile` 用实际负载定位热点（并非所有语言都有这两条路径的同等支持）。`bridge` 创建绑定，`record` 运行原实现保存样本；编码智能体编写 Rust，工具用 `diff` 和 `gate` 做差分、构建及质量检查。已知差异若需保留，由人确认，不由智能体自行放行。
- **整应用分批切流。** 对 CLI 或 HTTP 服务，`app record` 录制应用边界行为，`app front-door` 生成 Rust 入口，未迁移请求仍可走原实现。检查回放匹配与回退率两个指标；剩余契约和回退证据需处理后再考虑 `app lift`。
- **看清实验口径。** 上游 Prettier 示例记录了 17,224 个匹配用例，其中 15,861 个走 Rust，其余回退到原版。59 个文件的 CLI 性能对比包含 Node 启动开销；回放全匹配不代表已全部转成 Rust，更不代表所有输入都等价。

```mermaid
flowchart LR
  A["选择热点与旧版行为契约"] --> B["创建跨语言绑定"]
  B --> C["运行旧实现并录制样本"]
  C --> D["编码智能体实现 Rust 单元"]
  D --> E{"构建、差分和门禁都通过？"}
  E -->|否| D
  E -->|是| F["在支持的绑定上启用或人工验收"]
  F --> G["检查实负载与回退路径"]
```

## 源码运行时序图

对应固定提交的 [CLI 分派](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/src/main.rs#L2711) 与 [单元迁移编排](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/src/go.rs#L381)。图中只展示单元 `go`，不把整应用的 `app replay` 混入同一条调用链。

```mermaid
sequenceDiagram
  participant C as CLI
  participant G as go::go
  participant O as 原程序与录制器
  participant A as 外部编码智能体
  participant V as 构建与验证
  C->>G: Cmd::Go 分派
  G->>O: profile_for 运行负载并选取热点
  G->>G: 创建或复用 bridge crate
  G->>O: 记录样本或验证已有录制
  G->>G: 写迁移任务说明
  opt 配置了 agent 且需要实现或修复
    G->>A: 交给外部 agent 写入 Rust 实现
  end
  G->>V: check 编译并重放 diff
  V-->>G: 差异计数和比对结果
  opt 差分通过且无已知差异豁免
    G->>V: gate 检查编译、测试与行为证据
    V-->>G: 门禁状态
  end
  opt 验证通过且该移植路径支持启用
    G->>G: enable 并记录切换
  end
```

## 工程实践

1. 从离线、无硬件副作用的函数开始。用合成或脱敏样本覆盖正常输入、边界值、非法输入与序列化差异，为旧实现已知错误另写断言。
2. 同时记录端到端延迟、批处理吞吐和回退率。单次 FFI 调用的成本可能抵消迁移收益；控制周期、超期降级与真机回归应独立验收。
3. 只在隔离副本和测试依赖上录制；旧程序会真实执行。核对录制文件与外部编码智能体可读范围，避免把敏感参数、令牌或响应上传或提交。

## 局限与风险

- 有限样本匹配不是形式化证明，也不能保证无副作用及并发、超时等未覆盖行为。比较哪些错误字段、哪些调用可录制、支持哪种绑定，均取决于具体语言和参数。
- 上游状态表把真实外部项目验证和仅仓库夹具测试分开。固定快照的 Kotlin、PowerShell、Swift 属于后者，不能把其他语言的实测结果外推。
- 本次为官方资料与静态源码核对，未安装工具、执行上游脚本、运行编码智能体或复现性能。

## 关联页面

- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：把旧版行为、差分结果和人工审查结合起来。
- [机器人软件系统集成](../methods/robot-software-integration.md)：区分组件行为保持、接口兼容与系统级时序验收。
- [Keploy](keploy.md)：侧重服务 API 请求响应与依赖替身；Rust Anything 可在函数绑定边界验证迁移。

## 参考来源

- [Rust Anything 一手资料与源码核对记录](../../sources/repos/rust-anything.md)

## 推荐继续阅读

- [上游真实项目案例及测试范围](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/docs/real-world.md)
- [语言和命令验证状态](https://github.com/erkamyaman/rust-anything/blob/f30047fe935e2aabc672bab1b582740322364b7c/docs/STATUS.md)

---
type: entity
tags: [repo, tooling, software-engineering, api-testing, regression-testing]
status: complete
updated: 2026-12-11
project_id: keploy
project: https://keploy.io/
code: https://github.com/keploy/keploy
repository_owner: keploy
summary: "Keploy 把应用收到的请求及响应保存成回归用例，把数据库和外部服务调用保存成替身，再在新版本上重放并比对响应。"
sources:
  - ../../sources/repos/keploy.md
original:
  - ../../sources/repos/keploy.md
related:
  - ../methods/robot-software-integration.md
  - ../methods/coding-agent-verification-loops.md
---

# Keploy: Traffic Recording and Replay for API Regression · API 流量录制回放与回归测试

## 一句话定义

先在测试环境跑一次业务流程。Keploy 记录应用**收到的请求与返回的响应**，也记录应用**发给依赖的调用与依赖的响应**。回归时运行新版应用，重送原请求，由替身应答匹配的依赖调用，再比较新版与原版的响应。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| API | Application Programming Interface | 这里指待测应用接收请求或调用依赖的接口 |
| CLI | Command-Line Interface | 执行录制与测试的命令行工具 |
| eBPF | Extended Berkeley Packet Filter | 官方文档所述 Linux 捕获路径使用的内核机制 |
| CI | Continuous Integration | 在改动提交后自动执行回归检查 |

## 为什么重要

假设机器人任务服务收到一次「创建取放任务」请求，先查任务配置，再向调度服务登记。普通回归用例得手写请求、预期响应和依赖替身；Keploy 可以从一次受控调用保留下这些样本，而不必为录制改写应用业务代码。它检查的是**新版服务能不能在同样条件下作出同样的响应**，不是机械臂是否真的完成了取放。

## 核心原理

- **录制时用真实依赖。** 应用正常处理请求；支持的出站调用经过录制代理后被保存为 mock（依赖替身）。入站请求与应用的实际响应形成回归用例。
- **回放时运行新版应用。** 测试端重发原请求；匹配到的出站调用由代理返回录制响应。不能把未录制或未支持的调用也当作已经隔离。
- **判定来自响应差异。** 录下来的响应是行为基线，未必正确。时间戳、动态 ID 可按需排除，但状态码、错误码和安全相关字段不应被一并忽略。

```mermaid
flowchart LR
  A["在测试环境执行代表性 API 请求"] --> B["录制：应用调用测试依赖"]
  B --> C["保存请求与响应作为用例"]
  B --> D["保存出站调用作为 mock"]
  C --> E["回放：向新版应用重发请求"]
  D --> F["代理应答匹配的依赖调用"]
  E --> F
  E --> G["比较记录响应与新版响应"]
  F --> G
  G --> H["输出通过或差异报告"]
```

## 源码运行时序图

依据[锁定提交的录制服务](https://github.com/keploy/keploy/blob/64755fdb7a770fc61d0743a84fdd8a63637b83b9/pkg/service/record/record.go)和[回放服务](https://github.com/keploy/keploy/blob/64755fdb7a770fc61d0743a84fdd8a63637b83b9/pkg/service/replay/replay.go)核对。图示常见 HTTP 用例，不覆盖流式响应的特殊路径。

```mermaid
sequenceDiagram
  participant C as Keploy CLI
  participant S as Recorder / Replayer
  participant A as Agent / Proxy
  participant U as 待测应用
  participant D as 用例与 mock 存储
  participant R as 报告存储
  C->>S: cli.Record 调用 Recorder.Start
  S->>A: instrumentation.Setup 并接收 GetIncoming 与 GetOutgoing
  A-->>S: 入站用例帧与出站 mock 帧
  S->>D: InsertTestCase 与 mock 写入
  C->>S: cli.Test 调用 Replayer.Start
  S->>S: RunTestSet
  S->>D: GetTestCases 并准备本组 mock
  S->>U: simulate 重送已录请求
  U->>A: 调用依赖
  A-->>U: 命中时返回录制响应
  U-->>S: 实际 HTTP 响应
  S->>S: compareHTTPRespForReplay 比对响应
  S->>R: InsertTestCaseResult 写入结果
```

## 工程实践

1. 从测试环境的一条正常流程和一条已知错误流程开始。为失败场景保留明确的状态码和错误契约；不要把误录的失败当成正常基线。
2. 只用合成、脱敏数据以及测试账号。录制可能触发实际写操作，使用非生产依赖；确认回放环境限制外部网络，检查用例、mock 和报告里是否含令牌、个人信息或内部地址。
3. 将回放用于机器人任务服务、设备管理后台或模型推理网关的接口回归。ROS 2 话题、控制周期、丢包降级和物理执行结果应另有验收项。

## 局限与风险

- 无需改业务代码不等于无需配置。官方文档区分 Linux 的 eBPF 路径与 macOS、Windows 的用户态路径；目标协议、权限和部署方式须单独确认。
- [官方架构文档](https://keploy.io/docs/keploy-explained/how-keploy-works/#what-stays-on-your-machine)记录的 CLI 3.9.31 登录场景会把通过自动回放的 mock 和报告上传到其服务；不能因本地生成文件或仓库是 Apache-2.0 就推断数据始终留在本机。
- 录制回放覆盖的是已采样交互，不代替业务断言、真实依赖集成测试、硬件在环验证或端到端安全验收。本次仅核对文档与源码，未安装或执行 Keploy。

## 关联页面

- [机器人软件系统集成](../methods/robot-software-integration.md)：区分 HTTP 接口回归与 ROS 2 数据新鲜度、硬件故障验收。
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：把可重复运行的回归结果作为改动证据，而不是依靠智能体自评。

## 参考来源

- [Keploy 官方文档、仓库与源码核对记录](../../sources/repos/keploy.md)

## 推荐继续阅读

- [Keploy 官方架构说明](https://keploy.io/docs/keploy-explained/how-keploy-works/)
- [Keploy CLI 命令参考](https://keploy.io/docs/running-keploy/cli-commands/)

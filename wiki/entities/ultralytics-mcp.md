---
type: entity
project_id: ultralytics-mcp
project: https://www.ultralytics.com/zh/mcp
tags: [ultralytics, mcp, tooling, computer-vision, object-detection, perception, agentic]
status: complete
updated: 2026-12-31
summary: "Ultralytics Platform 的 OAuth 远程 MCP：把数据集、候选标注、云训练、导出与部署封装为工具，区分客户端技能、服务端操作及实时边缘推理。"
original:
  - ../../sources/sites/ultralytics-mcp.md
  - ../../sources/repos/ultralytics-mcp-client.md
sources:
  - ../../sources/sites/ultralytics-mcp.md
  - ../../sources/repos/ultralytics-mcp-client.md
related:
  - ./ultralytics.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/object-detection.md
---

# Ultralytics MCP：对话式视觉模型开发工作流

## 一句话定义

通过远程 MCP 与 OAuth，把自然语言视觉研发任务转为 Ultralytics Platform 的数据、标注、训练、导出和部署操作；它是管理视觉模型生命周期的编排接口，不是机器人实时检测器或新的模型架构。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCP | Model Context Protocol | AI 助手调用平台工具的协议 |
| OAuth | Open Authorization | 用户授权账户访问范围 |
| VLM | Vision-Language Model | 按类别提示生成候选标注 |
| YOLO | You Only Look Once | 可训练并部署的目标检测模型族 |
| API | Application Programming Interface | 平台的资源与任务接口 |
| ONNX | Open Neural Network Exchange | 面向边缘设备的模型交换格式 |

## 为什么重要

机器人感知开发不止是模型推理；标注、数据划分、训练、导出和评测常反复进行。对话 Agent 可以按现有模型和数据资源调度这些步骤，同时把计算重活交还视觉平台。部署到机器人时应把低频研发编排与机载高频感知分开。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 超光速视觉（Ultralytics） |
| 官方项目 | [中文产品页](https://www.ultralytics.com/zh/mcp)；[技术文档](https://docs.ultralytics.com/platform/mcp) |
| 发布说明 | [2026-12-07 官方博客](https://www.ultralytics.com/blog/mcp-server-claude-ultralytics) |
| 连接 | `https://platform.ultralytics.com/mcp`；Streamable HTTP + OAuth |
| 公开资料 | 客户端配置、技能仓、OpenAPI REST 契约；没有确认完整托管服务端源码 |
| 许可和费用 | 客户端配置/技能仓 AGPL-3.0；平台计费、模型许可另核对 |

## 核心机制与流程

官方文档称根据与 SDK 共用的 OpenAPI 描述生成工具，名称由资源和方法组成。服务端仅暴露已授权的工具、排除秘密字段和要求秘密的操作；权限还受工作区角色约束。以下是公开文档的工作流抽象，并非服务端实测调用链。

```mermaid
flowchart TD
  goal["用户描述检测目标"] --> host["Agent 选择 MCP 工具"]
  host --> authz["OAuth 授权与工作区角色"]
  authz --> data["查询项目、创建或导入数据集"]
  data --> label["VLM 候选标注"]
  label --> review["人工审核与独立留出集"]
  review --> estimate["训练费用估算与预算确认"]
  estimate --> train["提交云训练并轮询结果"]
  train --> evalm["验证指标并选定模型版本"]
  evalm --> exportm["导出 ONNX 或 TensorRT 等"]
  evalm --> endpoint["创建托管端点并测试"]
  exportm --> edge["机载推理与独立实时验收"]
```

### 工具及完成条件

| 阶段 | 文档示例工具 | 验收信号 |
|---|---|---|
| 账户及定位 | account_summary、projects_list、datasets_list | 账户、工作区、slug 与 ID 一致 |
| 数据 | datasets_ingest、datasets_create_batch、images_predict | 导入/标注任务完成，人工抽检候选框 |
| 训练 | training_estimate、training_start、models_training | 估算不等于实际费用；取得最终训练状态及验证结果 |
| 导出 | exports_create、exports_retrieve | 导出完成且可取得指定版本制品 |
| 部署 | deployments_create、deployments_retrieve、deployments_predict | 端点状态及预测回执；另测生产时延 |
 
### 权限与资源

View 为必选，其余 Create and edit、Train and deploy、Delete 可独立授权。只读配置需去掉后三项；欲阻止额度消耗，至少去掉创建编辑和训练部署。删除模型或项目可能连带取消训练、永久删除部署；恢复模型不等于恢复端点。工具标记具有副作用不等于所有客户端必定要求确认。

## 源码运行时序图

**托管服务端源码时序不适用**：已核读 [客户端配置及技能](../../sources/repos/ultralytics-mcp-client.md)，仓库只公开连接器 manifest、MCP URL/OAuth 配置和指导文本，未确认服务端工具注册、权限执行及训练队列实现。下图仅按文档和连接配置表示协议调用，不声称复现服务端内部代码。

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户
    participant H as MCP Host
    participant A as OAuth 授权服务
    participant M as Ultralytics MCP
    participant P as Platform API
    U->>H: 连接并选择权限
    H->>A: OAuth 认证与授权
    A-->>H: 授权结果
    H->>M: account_summary
    M->>P: 读取账户摘要
    P-->>M: 工作区、计划与资源
    M-->>H: 已授权结果
    H->>M: training_estimate
    M-->>H: 费用估算
    H-->>U: 提供预算供确认
    U->>H: 确认训练
    H->>M: training_start
    M-->>H: 任务标识与初始状态
    loop 等待后台完成
        H->>M: models_training
        M-->>H: 当前任务状态
    end
```

## 工程实践

- 官方 Codex 接入示例：`codex mcp add ultralytics --url https://platform.ultralytics.com/mcp`，再运行 `codex mcp login ultralytics`；Claude Code、Cursor 及其他支持远程 OAuth 的应用参考设置文档。这里只记录命令，不为用户安装或授权。
- 区分 Ultralytics YOLO Agent Skills（指导本地 `yolo`、Python 或平台 CLI 工作流程），Ultralytics MCP（实际操作已授权云工作区）和 REST/SDK（无人值守批处理须自行处理轮询、错误和幂等性）。
- 机器人示例（建议流程，未运行）：为抓取物体或工位零件建立数据集，审核遮挡与运动模糊样本，按物体/场景划分留出集；训练后导出 ONNX，固定模型及标定版本，机载评测检测准确率、p95/p99 延迟、观测年龄和失效回退。不要用远程对话调用作为 50 Hz 运控输入。

## 验证与评测

2026-12-31 实际短链跳转官方中文页 HTTP 200；完整技术文档与发布文章已核读。公开 OpenAPI v0.2.28，72 REST 路径 / 102 HTTP 操作（非 MCP 工具数量）；关键信息与 GET account summary、POST training estimate/start、POST batch predict/export/deploy 路径核对一致。官方技能/manifest 静态 CI Python 步骤成功：8 技能、8 metadata、5 manifests。未授权账户、未实测远程工具、云训练、实际费用、部署推理或真机效果。

## 局限与风险

- API 和 MCP 共用账户限流；工具不能上传本地文件。预测 source 允许公开 URL 或 base64，本地批量上传改由平台或 REST API。无后端的纯浏览器应用无法连接。
- 云训练、托管部署、收费自动标注及推理扣工作区 Credits，开通自动充值可能使用绑定卡；估算不是承诺，实际 GPU 时间可能更长。
- 数据与工具结果进入经授权的服务/应用，敏感图像、人员隐私和团队项目须事先核对权限、数据政策与标注质量。
- MCP 是开放协议，不意味着托管端实现开源，也没有官方可独立复现的 MCP 性能或机器人任务成功率。已导出 YOLO 制品仍须依据许可及硬件独立验收。

## 关联页面

- [Ultralytics YOLO 工程主仓](./ultralytics.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
- [目标检测](../methods/object-detection.md)
- 将数据标注和云训练工具接入检测模型工作流，部署时单独评估设备侧输入和推理时延。[机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)
- [Agentic Robotics 纵深 Stage 1](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [官方项目与文档核读归档](../../sources/sites/ultralytics-mcp.md)
- [官方客户端配置、技能及静态验证归档](../../sources/repos/ultralytics-mcp-client.md)
- [官方技术文档](https://docs.ultralytics.com/platform/mcp)

## 推荐继续阅读

- [Ultralytics MCP 权限与接入](https://docs.ultralytics.com/platform/mcp)
- [Agent Skills 开源仓](https://github.com/ultralytics/skills)
- [Platform REST API](https://docs.ultralytics.com/platform/api/)

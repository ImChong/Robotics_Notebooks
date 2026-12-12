---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, linux-foundation]
status: complete
updated: 2026-12-12
project_id: mlflow
code: https://github.com/mlflow/mlflow
repository_owner: mlflow
original:
  - ../../sources/repos/mlflow.md
summary: "MLflow：提供可自托管的实验记录、参数与工件追踪、模型注册和部署生命周期管理，当前生态也扩展到LLM与Agent；机器人团队可用其统一保存训练运行与候选模型，而不绑定单一云平台。"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/repos/mlflow.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# MLflow

[MLflow](https://github.com/mlflow/mlflow) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

提供可自托管的实验记录、参数与工件追踪、模型注册和部署生命周期管理，当前生态也扩展到LLM与Agent；机器人团队可用其统一保存训练运行与候选模型，而不绑定单一云平台。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Sim2Real | Simulation to Real | 仿真到真机部署主线 |
| RL | Reinforcement Learning | 训练与评测常用框架 |
| API | Application Programming Interface | 仿真/中间件编程接口 |
| SDK | Software Development Kit | 真机与工具链开发套件 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「工程与实机部署」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

客户端先创建 experiment/run，随后记录标量数据或上传文件；后者由 run 的 artifact URI 决定仓库，和指标元数据可以走不同存储。

```mermaid
flowchart LR
    A[训练与评测进程] --> B[建 experiment 和 run]
    B --> C[参数和指标到 Tracking Store]
    B --> D[日志与检查点到 Artifact Repository]
    C --> E[对照实验与候选模型]
    D --> E
```

## 源码运行时序图

以下时序图依据 `mlflow/mlflow` 仓库 固定提交 `c2836223`源码核对绘制（已检查 `mlflow/cli/__init__.py`、`mlflow/server/__init__.py`、`mlflow/tracking/fluent.py`、`mlflow/tracking/_tracking_service/client.py`）。

```mermaid
sequenceDiagram
  autonumber
  actor User as 训练脚本 / 开发者
  participant CLI as mlflow/cli/__init__.py
  participant Srv as mlflow/server/__init__.py
  participant Fluent as mlflow/tracking/fluent.py
  participant Client as TrackingServiceClient
  participant Store as Tracking Store (utils._get_store)
  participant Art as ArtifactRepository

  Note over CLI,Srv: 服务端启动（mlflow server / mlflow ui，AliasedGroup 映射 ui -> server）
  CLI->>CLI: server() 解析 --backend-store-uri / --default-artifact-root
  CLI->>Srv: initialize_backend_stores(...) 初始化元数据与工件根路径
  CLI->>Srv: _run_server 启动服务；默认 Uvicorn + FastAPI

  Note over User,Art: 训练进程实验记录（Fluent API -> TrackingServiceClient）
  User->>Fluent: set_experiment(...) & start_run(run_name=...)
  Fluent->>Client: MlflowClient() 初始化（解析 tracking_uri -> self.store）
  Fluent->>Client: create_run(experiment_id, tags=resolved_tags)
  Client->>Store: store.create_run(...)
  Store-->>Fluent: ActiveRun (run_id)
  loop 训练迭代记录
    User->>Fluent: log_param() / log_metric() / log_metrics()
    Fluent->>Client: log_param() / log_metric() / log_batch()
    Client->>Store: 写入参数与时序指标（本地 Store 或 RestStore -> Server）
  end
  User->>Fluent: log_artifact(local_path, artifact_path)
  Fluent->>Client: fluent.log_artifact 经 MlflowClient 委托 TrackingServiceClient
  Client->>Art: 通过 run 的 artifact_uri 选仓库，再上传文件
  User->>Fluent: end_run(status="FINISHED")
  Fluent->>Client: set_terminated(run_id, status)
  Client->>Store: 更新 Run 状态与结束时间
```

## 工程实践

给同一组种子创建独立 run，存训练配置、环境与代码版本、评测协议、模型校验值和回放工件。指标写入 tracking store，检查点等大文件经 artifact repository；先验证部署路径与存储保留规则，不默认服务器和客户端看到同一目录。

## 局限与风险

Tracking 不是训练调度器或实时日志总线；每控制周期同步记录会影响执行时序。模型注册不证明可部署或真机安全；发布前仍验收观测、动作契约与工作负载。远端服务的权限、工件去向及隐私独立检查。

## 关联页面

- [PPO](../methods/ppo.md)：以 run 记录种子、采样预算和具体评测结果。
- [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)：分别登记仿真和真机证据，保留模型和观测契约。

- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [机器人策略学习流程 · Robot Policy Learning](../methods/robot-policy-learning.md)：了解机器人策略训练过程中超参数追踪、评估指标记录与候选检查点管理的实验工程实践。
- [AI Model Inference and Serving · AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：对照模型注册后接入标准推理服务并跟踪部署版本与性能的生命周期管理流程。

## 参考来源

- [官方 README 与源码固定版本](https://github.com/mlflow/mlflow/tree/c283622363470a75847a81fc336a054b6a540f5f)。

- [MLflow 来源归档](../../sources/repos/mlflow.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/mlflow/mlflow)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)

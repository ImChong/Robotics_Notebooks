# NVIDIA/OpenShell

- **核对范围：** 官方 Architecture 文档与源码快照 e95abc274e27b2ac9b9fc4102f0cc68ff55acaeb；核对沙箱创建入口、计算驱动与受控流量路径。静态查阅，未进行安全测试。
- **通读：** 已完成

> 来源归档

- **标题：** OpenShell — safe runtime for autonomous AI agents
- **类型：** repo
- **组织：** NVIDIA
- **代码：** <https://github.com/NVIDIA/OpenShell>
- **文档：** <https://docs.nvidia.com/openshell/latest/>
- **许可：** Apache License 2.0
- **Stars：** ~8k+（2026-09-29，随时间变化）
- **入库日期：** 2026-09-29
- **一句话说明：** **Agent-first 开源运行时**：声明式 YAML 策略 + 内核级沙箱，限制文件/进程/网络/推理路由；Gateway 管理多沙箱生命周期，Supervisor 在 agent 进程外执行 L7 策略与 OCSF 审计。
- **沉淀到 wiki：** [`wiki/entities/nvidia-openshell.md`](../../wiki/entities/nvidia-openshell.md)
- **关联博客：** [`nvidia_open_agent_safety_platform_2026-09-28.md`](../blogs/nvidia_open_agent_safety_platform_2026-09-28.md)、<https://developer.nvidia.com/blog/add-runtime-controls-to-ai-agents-with-nvidia-openshell/>

## 开源边界（步骤 2.5）

| 项 | 结论 |
|----|------|
| **状态** | **已开源**（Apache-2.0；仓内 LICENSE） |
| **代码** | <https://github.com/NVIDIA/OpenShell> |
| **定位** | **运行时 / 控制平面** — 包装 Claude Code、Codex、OpenCode、Copilot CLI 等，不要求改 agent 源码 |
| **非本仓范围** | **NVIDIA Sentry**、BlueField-4 硅内执行属于 [Open Agent Safety Platform](../sites/nvidia-open-agent-safety-platform-developer.md) 硬件层，非 OpenShell GitHub 交付物 |

## README / 文档要点（2026-09-29）

- **双层治理：** 内核 instrumentation 强制 syscall/文件/网络；**formal verification** 在策略变更批准前分析新增权限风险。
- **策略维度：** Filesystem / Network（可热更新 `openshell policy set|update`）/ Process / Inference（模型 API 路由到受控后端）。
- **凭证：** **Providers** — API key 等经注入环境变量，**不写入沙箱文件系统**。
- **默认网络：** default-deny；L7 可区分同 API 的 read vs write（GET vs POST）。
- **审计：** 策略决策记录为 **OCSF**；拦截时可返回描述性错误供 agent 自修正。
- **安装：** `curl -LsSf .../install.sh | sh` 或 `uv tool install -U openshell`；依赖可达 Gateway + Docker/K8s/Podman/MicroVM 等 compute driver。
- **云试跑：** Brev Launchable（README 链接 `env-3Ap3tL55zq4a8kew1AuW0FpSLsg`）。

## 对 wiki 的映射

- [NVIDIA OpenShell](../../wiki/entities/nvidia-openshell.md)
- [NVIDIA Open Agent Safety Platform](../../wiki/entities/nvidia-open-agent-safety-platform.md)

## NVIDIA Open Agent Safety Platform（OASP） 的运行入口核对

- **提交及入口：** [`NVIDIA/OpenShell@04a241b4`](https://github.com/NVIDIA/OpenShell/tree/04a241b47dd3f0b90cb2e4ca8022a0bf9d6eff0c) · [`README.md`](https://github.com/NVIDIA/OpenShell/blob/04a241b47dd3f0b90cb2e4ca8022a0bf9d6eff0c/README.md)、[`crates/openshell-cli/src/main.rs`](https://github.com/NVIDIA/OpenShell/blob/04a241b47dd3f0b90cb2e4ca8022a0bf9d6eff0c/crates/openshell-cli/src/main.rs)、[`crates/openshell-cli/src/run.rs`](https://github.com/NVIDIA/OpenShell/blob/04a241b47dd3f0b90cb2e4ca8022a0bf9d6eff0c/crates/openshell-cli/src/run.rs)
- **核对结果：** 图仅核验参考架构的 OpenShell 软件路径。DPU 执行与硬件监控依赖另外的组件。
- **对应条目：** [NVIDIA Open Agent Safety Platform（OASP）](../../wiki/entities/nvidia-open-agent-safety-platform.md)
- **原文：** [项目原文](../sites/nvidia-open-agent-safety-platform-developer.md)

## 固定版本与范围

- [官方 Architecture](https://github.com/NVIDIA/OpenShell/blob/e95abc274e27b2ac9b9fc4102f0cc68ff55acaeb/docs/about/architecture.mdx)；[CLI create](https://github.com/NVIDIA/OpenShell/blob/e95abc274e27b2ac9b9fc4102f0cc68ff55acaeb/crates/openshell-cli/src/run.rs)；[计算入口](https://github.com/NVIDIA/OpenShell/blob/e95abc274e27b2ac9b9fc4102f0cc68ff55acaeb/crates/openshell-server/src/compute/mod.rs)。
- 控制平面管理生命周期，计算驱动建立边界；Supervisor 在受信一侧确认隔离后授权工作负载启动。审查结果与部署模式相关，不能替代实际环境验收。

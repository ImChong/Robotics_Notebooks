---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, resource]
status: complete
updated: 2026-12-10
code: https://github.com/hiyouga/llamafactory
summary: "Unified fine-tuning of 100+ LLMs."
related:
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/repos/pai_awesome_resource_126_llamafactory.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original: ../../sources/repos/pai_awesome_resource_126_llamafactory.md
---

# LlamaFactory

**LlamaFactory** 收录于 awesome-physical-ai（aichr）**第 126/384** 条，分组 **Frameworks & Libraries**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Unified fine-tuning of 100+ LLMs.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| VLA | Vision-Language-Action | 资源条目常见落点 |
| Sim2Real | Simulation to Real | 部署与迁移对照 |

## 为什么重要

- Unified fine-tuning of 100+ LLMs.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 126/384 |
| 分组 | Frameworks & Libraries |
| 来源清单 | aichr |
| 主链接 | <https://github.com/hiyouga/LlamaFactory> |
| 代码/仓库 | <https://github.com/hiyouga/llamafactory> |

## 核心原理

Unified fine-tuning of 100+ LLMs.

该条目在 Physical AI 清单中的角色是 **resource**，分组 **Frameworks & Libraries**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://github.com/hiyouga/LlamaFactory> |
| 代码/仓库 | <https://github.com/hiyouga/llamafactory> |
| 开源核查 | 以项目页 / GitHub 实际链接为准（清单可能滞后） |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

依据 `hiyouga/LLaMA-Factory` `src/llamafactory/cli.py`，展示 CLI 命令路由至 v1 或标准 `launcher.launch()` 执行训练、微调、导出或 WebUI 的入口流程。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as "llamafactory-cli (cli.py::main)"
  participant Env as "is_env_enabled('USE_V1')"
  participant Launch as "launcher.launch()"
  participant WF as "train / eval / webui / api 工作流"
  CLI->>Env: 检查环境变量切换 v1 或默认入口
  Env->>Launch: 分发 CLI 子命令与 YAML 超参数配置
  Launch->>WF: 执行 LoRA/QLoRA/SFT/DPO 训练、推理服务或 Gradio UI
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 机制与架构图

```mermaid
flowchart LR
    IDX["awesome-physical-ai (aichr 126/384)"] --> GRP["Frameworks & Libraries (resource)"]
    GRP --> ENT["LlamaFactory"]
    ENT --> FT["统一微调框架 (Unified Fine-Tuning)"]
    FT --> LLM["多模型适配 (100+ LLMs)"]
    LLM --> APP["Physical AI 下游应用 (VLA / Sim2Real)"]
    ENT -.->|"核对官方仓与 API"| REPO["GitHub 官方仓 (hiyouga/LlamaFactory)"]
```

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [VLA（Vision-Language-Action）](../methods/vla.md)：为 VLA（视觉-语言-动作）策略所依赖的语言骨干与多模态底座模型提供统一的高效微调工具链。
- [机器人策略学习流程 · Robot Policy Learning](../methods/robot-policy-learning.md)：在机器人策略学习流程中可用于微调高层指令理解或任务规划模块，提升策略对自然语言指令的泛化能力。

## 参考来源

- [`sources/repos/pai_awesome_resource_126_llamafactory.md`](../../sources/repos/pai_awesome_resource_126_llamafactory.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://github.com/hiyouga/LlamaFactory>

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://github.com/hiyouga/LlamaFactory)

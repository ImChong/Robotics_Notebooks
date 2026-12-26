---
type: entity
project_id: osworld-v2
arxiv: "2606.29537"
project: https://osworld-v2.xlang.ai/
code: https://github.com/xlang-ai/OSWorld-V2
tags: [paper, benchmark, computer-use, llm-agents, evaluation, open-source, hku, ucsd, columbia, ucsb, mila, uw-madison, alibaba]
status: complete
updated: 2026-12-25
related:
  - ../concepts/ai-agent-evaluation.md
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/coding-agent-verification-loops.md
  - ./nvidia-noca.md
  - ./aether-rsiagent.md
  - ./paper-agent-s3.md
original:
  - ../../sources/papers/osworld_v2_arxiv_2606_29537.md
sources:
  - ../../sources/papers/osworld_v2_arxiv_2606_29537.md
  - ../../sources/repos/osworld_v2_1.md
  - ../../sources/sites/osworld_v2_leaderboard.md
summary: "OSWorld 2.0 是108项长时程电脑操作工作流基准，2.1是2026-09-16发布的锁定任务、素材、网站、代码及虚拟机的修订版。严格全完成、细分终态得分及独立安全检查区分完成度和副作用。2026-12-23榜单需按release、full/offline、步数及提交来源过滤；不是机器人控制成功率。"
---

# OSWorld 2.0 / 2.1：长时程电脑操作评测

[论文](https://arxiv.org/abs/2606.29537) · [项目与官方榜单](https://osworld-v2.xlang.ai/#leaderboard) · [官方代码](https://github.com/xlang-ai/OSWorld-V2) · [2.1 发布说明](https://github.com/xlang-ai/OSWorld-V2/releases/tag/osworld-v2.1) · [版本清单](https://github.com/xlang-ai/OSWorld-V2/blob/osworld-v2.1/benchmark_releases/osworld-v2.1.json)

| 机构 | 香港大学 XLANG Lab、加州大学圣地亚哥分校、哥伦比亚大学、加州大学圣巴巴拉分校、Mila、Uniphore、Snorkel AI、威斯康星大学麦迪逊分校、阿里巴巴 Qwen、俄亥俄州立大学、Simular、NeoCognition |
|---|---|
| 论文 | arXiv:2606.29537v2，实验固定 v2026.06.24 |
| 2.1 发布 | 2026-09-16；Git tag osworld-v2.1、commit 3d778a3c |
| 开源状态 | Apache-2.0 运行框架；完整题目/资产需 HF gated access，模型与云资源另计 |

## 一句话定义

OSWorld 测试智能体能否在有状态桌面和模拟网站上跨数百轮完成真实风格的工作流，并以可验证终态而非模型自己说「完成」评分。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CUA | Computer Use Agent | 计算机操作智能体 |
| GUI | Graphical User Interface | 可见桌面交互 |
| VM | Virtual Machine | 可重置虚拟机环境 |
| AMI | Amazon Machine Image | AWS 虚拟机镜像 |
| KVM | Kernel-based Virtual Machine | Docker guest 运行所需虚拟化 |
| CAD | Computer-Aided Design | 工程建模任务中的可验证几何 |

## 为什么重要

- 长程任务难点是状态一致性、动态信息与完整交付，单步点击正确不保证最终闭环成功。108 任务中有 69.6% 人工预计时长大于一小时，平均 27.25 个评分检查项。
- 映射机器人研发 Agent：工具链、训练调度、CAD验收、异常恢复和安全约束可借用这种独立核验思想，但不能用数字桌面得分替换物理操作成功率。论文附录 C.4 确有两项 LIBERO 软件环境相关任务，仍属于电脑工作流。
- 版本化评测（完整题集、素材、网站、代理代码及 VM）比混用滚动最新版更适合做跨方案对照。

## 核心原理与流程总览

```mermaid
flowchart LR
  A["真实工作流与人工标注"] --> B["固定任务初态和网站"]
  B --> C["Agent 观测与执行"]
  D["动态更新和用户模拟"] --> C
  C --> E["保存最终环境状态和产物"]
  E --> F["功能检查与受限模型判分"]
  E --> G["独立安全检查"]
  F --> H["Binary 和 Partial"]
  G --> I["副作用报告"]
```

- 收集真实工作需求，专家交叉审核；构建可重置初态与数据，终态评分不强制某一执行顺序；单元测试、双人任务复核、frontier-agent rollout 检查漏洞和误判。
- 任务使用模拟网站与实际桌面应用，cookie 单位隔离状态；动态消息改变任务语义，streaming 则是视觉场景在观测至动作之间变化，两者不同。缺信息时可主动询问任务模拟用户。
- Binary 指全部评分检查满足，Partial 是细分终态完成度；主得分不是安全得分。模型判分仅贡献总分 11.53%，单任务不超过 50%；E.1 的 Sonnet 4.6 judge 验证为 98.5% 检查项、98.6% 加权 agreement，但不是开放域无误。
- 对失败分别标记已处理、被阻塞、未遇到挑战，避免将未走到关键步骤视为能力不足、或将绕过挑战视为已解决（Table 4 / G.3）。

## 论文评测与分版本榜单对比

**论文 v2026.06.24，500 步，批量动作条件，Table 3：**

| 模型 | Binary (%) | Partial (%) | 平均输出 tokens/题 |
|---|---:|---:|---:|
| Claude Opus 4.8 max | 20.6 | 54.8 | 224K |
| Claude Opus 4.7 max | 18.2 | 48.91 | 150K |
| GPT-5.5 xhigh | 13.0 | 49.5 | 37.1K |

图 7 最长 bin（17题、163–360 分钟）所列四个模型全部为零；不能外推到后续 2.1。Task103 的 FreeCAD 202 步轨迹得 0.35，模型文件存在但主圆柱/槽几何未满足；Task008 493 步轨迹完成提交却仅 0.76，说明交付要验证每一项约束。

**官方榜单 2026-12-23 数据快照，筛选 v2.1 / full / 500 steps（10 行）：**

| 系统 | Binary (%) | Partial (%) | 来源 |
|---|---:|---:|---|
| openJiuwen CUA Memory + DeepSeek V4.1 Flash 1214 | 47.22 | 78.29 | self-reported |
| NVIDIA NOCA + Claude Opus 5.5 | 44.44 | 83.00 | self-reported |
| Claude Opus 5 max | 44.33 | 77.67 | official |
| Sai + Claude Opus 5 max | 41.67 | 79.38 | 第三方 |
| MuseSpark 1.3 max | 39.25 | 69.56 | official |

这些是公开 JSON 的记录而非本库复测；NOCA 最高 partial 与 openJiuwen 最高 binary 是不同维度。不同 harness、模型与可用工具也不同。offline 82 题、全量108题、旧版 OSWorld-Verified 必须分别看。详见[榜单快照](../../sources/sites/osworld_v2_leaderboard.md)。

## 结论

OSWorld 2.1 的核心价值是长程评测协议和可复核版本，而不只是一张排名表。

- 先固定与记录评测版本、全量或子集、动作/轮次预算、工具、模型、harness、随机运行次数。
- 同报 binary/partial；评测安全与主任务完成分开。只见可交付文件须进一步检验内容。
- 用任务级证据归因代替仅报均值；区分环境故障与真实能力失败。
- 在机器人研发平台上可借鉴版本、终态独立判分、动态变更检测；真正的真机质量还要加入物理约束和硬件验收。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as run_multienv_claude
  participant L as lib_run_single
  participant A as Agent
  participant E as DesktopEnv
  participant U as User simulator
  R->>L: run_single_example
  L->>A: reset
  L->>E: reset task and get observation
  loop until done or max steps
    L->>A: predict instruction and observation
    alt returns actions
      loop each action
        L->>E: step action
        E-->>L: observation and done
      end
    else no actions
      L->>U: respond to question when configured
      U-->>L: simulated answer
    end
  end
  L->>E: evaluate final state
  E-->>L: score
  L->>L: persist results and recording
```

实际代码路径为 `scripts/python/run_multienv_claude.py` → `lib_run_single.run_single_example` → `desktop_env/desktop_env.py`。每次批量推理可多个动作；即时 step reward 为占位，终态 score 由 evaluator 给出。另有多阶段及可选中途评估分支，不将上述图当作所有 runner 相同实现。

## 工程实践

| 组件 | 2.1 复现条件与证据 |
|---|---|
| 代码、任务、资产 | 固定 `osworld-v2.1`，`uv sync --frozen`，使用官方 task/asset downloader；两套 HF gated 数据需要登录/授权 |
| 网站 | 自托管 `Task-Web/OSWorld-web@osworld-v2.1` 与固定子模块；配置相应 host suffix |
| 虚拟机 | AWS 指定区域 AMI；Docker 约14.89 GB 压缩镜像与固定 runtime digest，需 KVM；两者不能默认等价 |
| 核验 | 本次实际验证11个公开文件 blob、5个Python AST、原版解析函数、108条哈希清单摘要与82题offline列表 |
| 运行 | 未申请 gated 权限、未部署 VM、未调用付费模型；不是本地全量评测 |

## 局限与风险

- 2.1 release 作者报告326项测试通过、AWS Task054 smoke；Task029 保留已知 120 秒 setup 超时；Docker VM 未实际启动，自托管网站未完整部署检验；没有全108任务 agent evaluation 的 release 验收。
- 论文是有限软件任务集合，模型与行为方法存在混杂；安全审计使用诊断子集。即使任务满分也可能有未授权操作或有害副作用。
- 官网榜单会更新；数据快照只供对应筛选时点的比较，不声称各系统统一硬件或评测协议细节完全等价。

## 关联页面

- [AI Agent 评测](../concepts/ai-agent-evaluation.md)
- [AI Benchmark Evaluation](../methods/ai-benchmark-evaluation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：版本冻结、终态验证与副作用检查可为设计具身任务评测提供协议参考。
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md) — 独立终态与产物验证，避免把文件存在或提交成功当作完整验收。
- [NVIDIA NOCA](./nvidia-noca.md)
- [RSIAgent](./aether-rsiagent.md)
- [Agent S3](./paper-agent-s3.md)
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 推荐继续阅读

- [版本锁定清单](https://github.com/xlang-ai/OSWorld-V2/blob/osworld-v2.1/benchmark_releases/osworld-v2.1.json)
- [2.1 官方评测指南](https://github.com/xlang-ai/OSWorld-V2/blob/osworld-v2.1/docs/PUBLIC_EVALUATION_GUIDELINE_v2.1.md)

## 参考来源

- [论文来源核读](../../sources/papers/osworld_v2_arxiv_2606_29537.md)
- [官方代码与release](../../sources/repos/osworld_v2_1.md)
- [官方榜单快照](../../sources/sites/osworld_v2_leaderboard.md)

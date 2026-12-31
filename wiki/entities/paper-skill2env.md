---
type: entity
project_id: skill2env
arxiv: "2612.31936"
code: https://github.com/NVlabs/Skill2Env
tags: [paper, nvidia, agentic-rl, reinforcement-learning, agent-skills, executable-environment, language-model, benchmark]
status: complete
updated: 2026-12-31
summary: "Skill2Env 把公开 Agent Skills 编译成 Harbor 终端任务，采用宿主 Oracle/NOP 双门控和结果/过程奖励；Qwen3.8-27B 的 TB2.1 从 49.4% 提升至 58.4%，公开数据与训练实验集不完全相同。"
original: ../../sources/papers/skill2env-arxiv-2612-31936.md
sources:
  - ../../sources/papers/skill2env-arxiv-2612-31936.md
  - ../../sources/repos/nvlabs-skill2env.md
  - ../../sources/datasets/skill2env-harbor.md
related:
  - ./paper-terminal-rsi.md
  - ./paper-reset-2611-31894.md
  - ./paper-wbc-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
---

# Skill2Env：把人类技能知识编译成可执行强化学习环境

[原文](https://arxiv.org/abs/2612.31936v1) · [代码](https://github.com/NVlabs/Skill2Env) · [Harbor 数据](https://hub.harborframework.com/datasets/skill2env/skill2env) · [Lite 数据](https://hub.harborframework.com/datasets/skill2env/skill2env-lite)

## 一句话定义

把公开 Agent Skills 中的人类工作流与质量规范编译成可执行、可验证、可重置的终端沙箱任务，使智能体从真实工具交互的结果与过程反馈中学习，而不是把技能文档直接当监督数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 从任务执行奖励优化模型 |
| NOP | No Operation | 空操作负对照，检测初态是否白给奖励 |
| GRPO | Group Relative Policy Optimization | 由同一任务的 rollout 组构造优势 |
| DPPO | Divergence Proximal Policy Optimization | 采用二元 KL 信任域的优化配方 |
| SFT | Supervised Fine-Tuning | 教师轨迹监督微调 |
| KL | Kullback–Leibler divergence | 限制训练与采样策略分布偏差 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Binfeng Xu、Jian Hu、Hao Zhang、Shaokun Zhang、Yifan Zhang、Michael Demoret、Jan Kautz、Yi Dong |
| 机构 | 英伟达（NVIDIA） |
| 日期 | 2026-12-19，arXiv v1 |
| 环境 | Harbor 终端任务、Docker 生成、rootless Apptainer rollout |
| 训练 | Qwen3.8-27B；Molt + Polar + Pi；2,400 任务一 epoch |
| 开源 | 任务生成代码 Apache-2.0、SkillHub（各自许可）、7,496 任务数据及 1,508 lite；训练模型与实验原始数据不等同公开发布 |

## 为什么重要

在 Agent-native 学习里，能力瓶颈常是缺少定义清楚、能重新执行并验证的环境，而非模型没有见过更多指令。公开技能包提供人类真实工作流和「应该怎样做」的规范，独立宿主验收则阻止只写漂亮解法却无法执行的任务进入训练。它为机器人环境自动构建提供一种可借鉴的数据契约；作者明确滤掉硬件依赖和物理副作用，所以不是机器人策略训练或真机性能证据。

## 核心原理与流程总览

论文 §3 的四阶段过程：Planner 读完整技能包，识别可核验工作流并调查真实公开资产；宿主按工作流适配的候选池采样任务原型、核验类型、复杂度、角色、语气、用户专业度；Creator 构造离线环境、指令、确定性测试和行为 rubric，最后写参考 solution；独立宿主锁镜像 digest、静态检查及双验收。所生成任务的正常求解阶段离线，生成阶段可联网，必要时以本地 fixture/stub 替代实时服务。

```mermaid
flowchart LR
  A["公开 Skills：SKILL.md、脚本、资料"] --> B["过滤与去重：SkillHub"]
  B --> C["Planner：工作流、真实资产、meta plan"]
  C --> D["宿主：采样六个任务轴"]
  D --> E["Creator：环境、指令、测试与 rubric"]
  E --> F["冻结评分契约后生成参考解"]
  F --> G["宿主静态核查并锁镜像 digest"]
  G --> H["Oracle 满分 + NOP 零分"]
  H -->|通过| I["Harbor 任务数据"]
  H -->|失败| J["拒绝候选"]
  I --> K["Pi / Polar 采样多轮交互"]
  K --> L["结果奖励 + 可选行为 rubric"]
  L --> M["Molt 异步更新模型权重"]
```

一个任务目录包含 instruction.md、task.toml、environment/Dockerfile、tests/test.sh、tests/rubric.md、solution/solve.sh。测试最多六个独立 [0,1] 指标，均值为结果奖励。Oracle 只说明已知参考解能通过，NOP 只说明不操作得不到奖励，二者不保证判据无漏洞或未知模型一定可解；不再以教师是否能完成筛选任务，改在组采样训练中通过零优势处理组内无差异情况。

## 源码运行时序图

固定 [8cef4aee](https://github.com/NVlabs/Skill2Env/tree/8cef4aeeb1e859a9ea9b8963e13af981672724fe) 的实际入口；下图展示公开任务生成器，而非尚未完整核实的模型训练链。

```mermaid
sequenceDiagram
  autonumber
  participant CLI as cli.main
  participant Batch as BatchRunner
  participant Pipe as SkillPipeline
  participant Codex as ContainerizedCodexRunner
  participant Check as TaskPostChecker
  participant Audit as BuildAuditor
  participant Harbor as HarborTrialRunner
  participant Out as output.publish_task
  CLI->>Codex: prepare generator image
  CLI->>Batch: discover_skills and run
  Batch->>Pipe: run per skill
  Pipe->>Codex: analyze workflows
  Pipe->>Pipe: sample_axes
  Pipe->>Codex: create task variant
  Pipe->>Pipe: write authoritative task.toml and size check
  Pipe->>Check: check structure, shell and privacy
  alt static checks pass
    Pipe->>Audit: audit task
    Audit->>Audit: resolve and pin base digests
    Audit->>Harbor: run oracle in fresh trial
    Audit->>Harbor: run nop in fresh trial
    Harbor-->>Audit: independent verifier rewards
    alt both gates pass
      Audit-->>Pipe: accepted
      Pipe->>Out: publish retained task locally
    else acceptance fails
      Audit-->>Pipe: rejected with reason
    end
  else static checks fail
    Check-->>Pipe: reject candidate
  end
```

版本与运行边界见[源码归档](../../sources/repos/nvlabs-skill2env.md)。16 个模块 AST 与 8 项奖励纯函数断言已过；未运行 Docker/Codex、训练或完整评测。

## 方法、评测与对比

### RL 训练与 reward

Molt 使用 Ray/FSDP2/vLLM，Polar 记录真实采样时 token ID、log probability，并 prefix merge 同一 harness 的多次完成为 trace，保留步级采样概率。DPPO 的 GRPO 优势除组内标准差，按 token 的二元 KL 和增益方向过滤（阈值 0.05）；FlashREINFORCE 变体使用减组均值的 Dr. GRPO 优势、不除标准差，整条 trace 的平均二元 KL ≤0.01 才纳入，以 trace 内均值而非所有 token 总数归一。DPPO 8 prompts×8 rollout、300 update；FlashREINFORCE 16×16、150 update，各一遍 2,400 任务，不是同 batch 或相同 rollout 数；理论满批分别 19,200、38,400 rollout，实际训练还排除超时等，不能从更新次数推出算力倍数。

可选 rubric 用 GPT-6 Astra judge 按 trace 输出 −5 至 5，奖励为结果均值加 0.2×judge 分数/5。通过测试和行为规范分开；加性奖励允许失败任务仍获正分，judge 不能检查完整文件系统。

### 结果（作者表 1，Pi harness 每任务五试验 pass@1）

| Qwen3.8-27B | TB2.1 成功率 | 79 项 S2EBench 严格通过 | S2EBench 均分 |
|---|---:|---:|---:|
| Base | 49.4% | 33.4% | 56.6% |
| DPPO outcome | 54.1% | 37.7% | 75.1% |
| DPPO outcome+rubric | 50.1% | 34.7% | 63.6% |
| FlashREINFORCE outcome | 58.4% | 40.5% | 78.5% |

- FlashREINFORCE 变体比底座分别 +9.0、+7.1 个百分点；S2EBench 均分 +21.9 点。不是独立受控的等预算算法排名。
- 表 2 的 200 个配对任务由同一 judge 比较行为与源 Skill：DPPO outcome 相对 base 偏好 54.5% vs 33.5%（12% 平局），rubric 73% vs 24%（3% 平局）。这是模型判分，不能证明人类价值对齐或机器人安全。
- GLM-5.3 SFT 让 Qwen3.5-4B 的 TB2.1 从 18.7% 降到 3.4%，27B 从 49.4% 降到 45.8%；论文认为教师/学生工具调用和思考风格不匹配可能是原因，未经单变量证实。

## 工程实践与局限

- 论文抓取 5k+ 技能、筛至约 3.4k，合成 7,971 个任务、GPT-5.6 Sol xhigh API 成本超过 9 万美元；官方当前源码树实际有 2,396 个 SkillHub SKILL.md。公开 7,496 任务集由 Kimi-K3-max 同流程重新生成（论文脚注），另有 1,508 lite。不能把公开任务数与论文 7,971、训练 2,400、79 项手审 S2EBench 混为一谈。
- 公开生成包 Harbor 0.16.0，而论文评测是 Harbor 0.22.0；独立 RL checkpoint、完整训练实验数据及单独 S2EBench 包未见可核实入口。项目自有 Apache-2.0，Skill 和资产仍分开遵守许可。
- 对机器人的类比建议（非论文实验）：把技能接口文档转成沙箱契约，冻结成功与违规判据，再构建能成功的参考策略和零动作负对照。实际硬件须另核查可达性、负载、接触、超时、人工安全审批与自动复位，不能通过终端测试推断这些条件。
- 模型对 13 个域的标注并非全面统计，judge 对 Skill 的偏好不代替独立的人类监督。长期训练、rubric 调参与未知任务族迁移仍待验证。

## 结论

Skill2Env 的独特贡献是将人类技能变成有环境、正确性和行为验收的强化学习数据，而不是生成另一份提示词目录。

- 优先构建能复位、可执行、独立可评分的任务，再追求数据规模。
- Oracle 与 NOP 同时验收，另外保留未参与生成的压力测试与盲测。
- 完成率、过程质量与失败/超时回合分别报告，不能只汇报 judge 总分。
- 复现时锁定实验集、发布数据、容器版本、rollout 批量与训练预算。
- 只有在机器人独立物理评测成立时，才能声称把终端 Agent 环境思想迁移到具身任务。

## 关联页面

- [Robot Agent Harness](../methods/robot-agent-harness.md)：借鉴可检查技能契约与有限重试，终端 sandbox 的执行接口不直接替代机器人实时安全层。
- [Embodied Agent Benchmarking](../methods/embodied-agent-benchmarking.md)：比较独立验收与可复位评测条件，物理任务需要额外的接触状态和真机观测证据。

- [Terminal-RSI](paper-terminal-rsi.md)：在固定终端评测中写回轨迹和权重；Skill2Env 重在生成训练环境。
- [RESET](paper-reset-2611-31894.md)：用一次示范建立具身世界及独立物理评分，供对比终端 sandbox 的局限。
- [WBC-Agent](paper-wbc-agent.md)：通过物理仿真反馈验证机器人全身技能程序，与 Skill2Env 从人类技能文字构建任务的方向互补。
- [RSI 纵深路线](../../roadmap/depth-rsi.md)：Stage 3 的验证锚与 Stage 2 的权重闭环。

## 参考来源

- [论文原文与附录归档](../../sources/papers/skill2env-arxiv-2612-31936.md)
- [官方仓库实现和测试核查](../../sources/repos/nvlabs-skill2env.md)
- [Harbor Hub 数据发布核查](../../sources/datasets/skill2env-harbor.md)

## 推荐继续阅读

- [原文 §3、§4、附录 A–D](https://arxiv.org/html/2612.31936v1)
- [Harbor 官方任务框架](https://harborframework.com)

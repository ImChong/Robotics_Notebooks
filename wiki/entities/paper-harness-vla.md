---
type: entity
tags:
  - paper
  - vla
  - manipulation
  - agentic
  - memory
  - deployment
  - frozen-policy
  - libero
  - robocasa
  - robotwin
  - tsinghua
  - striding-ai
  - purdue
  - casia
  - infinigence
  - hkust
  - zgca
status: complete
original:
  - ../../sources/papers/harness_vla_arxiv_2607_08448_full_reading_2026_11_15.md
updated: 2026-12-31
arxiv: "2607.08448"
code: https://github.com/RLinf/RPent
related:
  - ./paper-lento-1.md
  - ../methods/vla.md
  - ../concepts/behavior-tree-vla-orchestration.md
  - ../methods/aspire.md
  - ../overview/vla-open-source-repro-landscape-2025.md
  - ../tasks/manipulation.md
  - ./paper-dreamsteer-vla-deployment-steering.md
  - ./lingbot-vla.md
  - ./rldx-1.md
  - ./paper-eventvla-visual-evidence-memory.md
  - ./paper-robo-harness.md
  - ./paper-zetta.md
  - ./paper-embodiedskills.md
  - ./paper-robofoundry.md
  - ./paper-robodawn.md
  - ./deepseek-harness.md
sources:
  - ../../sources/papers/harness_vla_arxiv_2607_08448.md
  - ../../sources/papers/robo_harness_arxiv_2607_18060.md
  - ../../sources/papers/harness_vla_arxiv_2607_08448_full_reading_2026_11_15.md
  - ../../sources/sites/harnessvla-github-io.md
  - ../../sources/repos/rpent.md
summary: "Harness VLA（arXiv:2607.08448v3，清华等）：冻结 VLA 作可重试接触原语 vla_act，与固定解析原语由记忆增强 agentic planner 编排；参考种子蒸馏 Task/Global Memory 后对扰动场景重绑定。LIBERO-Pro 82.4%（+38.6 pp）、RoboCasa365 55.4%（+25.4 pp）、RoboTwin C2R 58.4%；代码 RLinf/RPent。"
---

# Harness VLA（Memory-Guided Agentic Manipulation · arXiv:2607.08448v3）

**Harness VLA**（*Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents*，[arXiv:2607.08448v3](https://arxiv.org/abs/2607.08448)，[PDF v3](https://arxiv.org/pdf/2607.08448v3)，[项目页](https://harnessvla.github.io/)，[代码 RPent](https://github.com/RLinf/RPent)；清华 / 跨步智能 / Purdue / CASIA / 无问芯穹 / HKUST / 中关村人工智能研究院）提出 **不微调 VLA、不膨胀技能库** 的 agentic harness：把冻结 Vision-Language-Action 暴露为可重试接触原语 `vla_act`，与固定解析原语（定位、过渡、搬运、导航、释放）由 LLM planner 组合；在参考种子上探索并写入 **Task Specific Memory** 与 **Global Memory**，部署时对扰动场景 **语义/空间重绑定**，而非重放参考坐标。

## 一句话定义

**冻结 VLA 只当接触专家；记忆增强的规划器学习「何时、如何」调用固定原语库，把分布外扰动留给编排与重试，而不是端到端策略本身。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 冻结的接触密集 visuomotor 策略，经 `vla_act` 调用 |
| TSM | Task Specific Memory | 参考种子成功原语轨迹（JSONL，空间参数符号化） |
| GM | Global Memory | 跨任务可复用成功规则与失败模型 |
| CC | Claude Code | 论文中一种 LLM planner 实例化 |
| C2R | Clean-to-Randomized | RoboTwin 干净场景记忆 → 随机化场景零额外探索迁移 |
| JSON | JavaScript Object Notation | 规划器与环境之间的原语调用契约 |

## 核心信息

| 字段 | 内容 |
|------|------|
| **机构** | 清华大学（Tsinghua）；跨步智能（Striding AI）；普渡大学（Purdue）；中国科学院自动化研究所（CASIA）；无问芯穹（Infinigence AI）；香港科技大学（HKUST）；中关村人工智能研究院（ZGCA） |
| **arXiv** | [2607.08448v3](https://arxiv.org/abs/2607.08448)（[PDF](https://arxiv.org/pdf/2607.08448v3)） |
| **开源** | **已开源**（2026-08-10 项目页复核）— [`RLinf/RPent`](https://github.com/RLinf/RPent)（`rpent` CLI；[英文文档](https://rpent.readthedocs.io/en/latest/) / [中文文档](https://rpent.readthedocs.io/zh-cn/latest/)；[HF RLinf](https://huggingface.co/RLinf)） |
| **冻结后端** | LIBERO：π_RLinf（π₀.₅-SFT）；RoboCasa365：RLDX-1；RoboTwin C2R：LingBot-VLA |
| **规划器** | Codex / Claude Code（及 RPent `api` 自定义） |

## 为什么重要

- **第三类「用好已有 VLA」路线：** 相对微调更强 backbone、或 [ASPIRE](../methods/aspire.md) 式 **技能库扩张**，Harness VLA 固定原语词汇，把增益归因于 **编排 + 记忆 + 可重试接触**。
- **与 [DreamSteer](./paper-dreamsteer-vla-deployment-steering.md) 互补：** DreamSteer 在动作 chunk 上做 WM 预演排序；Harness VLA 在 **原语级** 做 agentic 闭环与记忆复用——二者都强调 **冻结权重**。
- **扰动基准上的硬证据：** LIBERO-Pro / RoboCasa365 / RoboTwin C2R 覆盖语义重定向、布局交换、厨房长程与干净→随机化迁移。
- **工程可跟：** 官方仓对接 RLinf + openpi + LIBERO-Pro，仓库内已有 `resources/libero/memory/` 样例记忆。

## 核心原理

### 固定原语库（Table 1 摘要）

| 原语 | 类型 | 角色 |
|------|------|------|
| `move_to` / `move_pose` | 解析·复合 | 末端笛卡尔 / 共变姿态过渡 |
| `rotate_wrist` / `rotate_pitch` | 解析·原子 | 腕偏航/俯仰设定点 |
| `set_gripper` / `release` | 解析·原子 | 开合与释放后条件 |
| `navigate_to` / `move_base` | 解析（厨房） | 移动底座 staging |
| **`vla_act`** | **VLA** | 短 burst 冻结策略；接触密集相位 |

规划器只发 JSON 调用，不直接输出力矩或完整轨迹；部署期 **禁止发明新原语**。

### 流程总览

```mermaid
flowchart TB
  subgraph boot [Bootstrapping · 参考种子]
    OBS1[任务 ℓ + RGB-D + 本体]
    TRY[搜索过渡顺序 / 预接触位姿\nvla_act 时机 / 停止谓词 / 恢复]
    DIAG[诊断：进展 / 可恢复失败 / 不可恢复]
    TSM[Task Specific Memory\n符号化 JSONL 轨迹]
    GMEM[Global Memory\n成功规则 + 失败模型]
    OBS1 --> TRY --> DIAG
    DIAG --> TSM
    DIAG --> GMEM
  end
  subgraph deploy [Deployment · 扰动场景]
    RET[检索 TSM 骨架 + GM 规则]
    REBIND[从当前 RGB-D 重绑定\n物体 / 夹具 / 目标位姿]
    CALL[发出 JSON 原语]
    VLA[vla_act · 冻结接触专家]
    ANA[解析原语 · 非接触结构]
    RET --> REBIND --> CALL
    CALL --> VLA
    CALL --> ANA
  end
  TSM --> RET
  GMEM --> RET
```

## 源码运行时序图

对齐 [`RLinf/RPent`](https://github.com/RLinf/RPent) README：`rpent` CLI → planner → 原语工具 → 仿真 / 冻结 VLA。

```mermaid
sequenceDiagram
  autonumber
  actor U as 用户 / 评测脚本
  participant CLI as rpent.cli.main
  participant PL as Planner<br/>claude_code / codex / api
  participant TOOL as 对应 robot 的 toolkit
  participant MEM as 任务记忆与 Global Memory
  participant ENV as LIBERO-Pro / RoboCasa
  participant VLA as 冻结 VLA<br/>openpi π₀.₅ 等
  U->>CLI: rpent --robot libero --suite ... --planner ...
  CLI->>MEM: prepare_run_memory 准备任务与全局上下文
  CLI->>PL: 观测 + 任务 + 记忆上下文
  loop 回合直至成功或预算耗尽
    PL->>TOOL: JSON 原语调用
    alt action = vla_act
      TOOL->>VLA: prompt + max_chunks + stop
      VLA->>ENV: action chunks
      ENV-->>TOOL: 新观测 / 接触结果
    else 解析原语
      TOOL->>ENV: move_to / release / navigate_to ...
      ENV-->>TOOL: 新观测
    end
    TOOL-->>PL: 执行反馈
    opt Bootstrapping 成功
      PL->>MEM: 写回符号化轨迹 / 失败模型
    end
  end
  CLI-->>U: 成功率 / dashboard 流
```

复现路径（2026-11-15）：按环境安装 `pip install -e ".[libero-pro]"`，获取仿真资产、π0.5和SAM3权重后，使用 `rpent --robot libero --suite libero_object_swap ...`。当前CLI通过 `robot_spec.init_runtime` 与 `get_toolkit` 接入环境，再调用 `planner.solve`；论文附录A的文件REPL是论文协议，不能将当前工具后端逐文件当成同一版本。

## 工程实践

| 项 | 要点 |
|----|------|
| **安装** | 按环境选 `.[libero-pro]` / `.[robocasa]` / `.[robotwin]` / `.[franka]` |
| **权重** | HF `RLinf/rlinf-pi05-libero-130-fullshot-sft` 等 |
| **规划器** | Anthropic / OpenAI 兼容端点；`--dashboard` 可开实时监视 |
| **记忆资产** | 当前README指向HF的RPent-memory及任务/Global两层；复现须固定记忆版本 |
| **开源边界** | 2026-11-15 README已列Pi0.5/RLDX-1/LingBot、三类仿真与Franka/DualFranka支持；WAM与其他硬件逐项检查 |

## 实验要点

**覆盖与聚合：** Pro的RATS43.8%来自六个非Long单元，Harness82.4%来自八个；+38.6pp是论文headline口径，不能当作完全同覆盖消融。同冻结后端的八单元50.0%→82.4%更适合判断harness贡献。RoboCasa55.4%按18/16/16个任务加权，不能直接按180/80/80个rollout重算。C2R的zero-shot仍使用clean场景记忆，区别于无TSM/GM的Goal zero-shot。依据[完整原文与附录核对](../../sources/papers/harness_vla_arxiv_2607_08448_full_reading_2026_11_15.md)。

> 数字以 [arXiv:2607.08448v3](https://arxiv.org/pdf/2607.08448v3) / [项目页](https://harnessvla.github.io/) 为准。

| 设定 | Harness VLA | 对照要点 |
|------|-------------|----------|
| **标准 LIBERO overall** | CC **96.0%** | 冻结 π_RLinf **95.3%**（保持分布内） |
| **LIBERO-Pro overall** | CC **82.4%** / Codex **72.1%** | 相对 RATS 报道总体 **+38.6 pp**；π_RLinf **50.0%** |
| **RoboCasa365 加权总体** | Codex **55.4%** / CC **48.6%** | RLDX-1 **30.0%**（Codex **+25.4 pp**） |
| **RoboTwin C2R** | CC **58.4%** | 同冻结 LingBot-VLA **50.4%**；π₀.₅ **47.9%** |
| **零样本 Goal（无 TSM/GM）** | Goal-T **79.0%** / Goal-S **31.0%** | 位置交换更依赖 bootstrapped 轨迹骨架 |

**机制结论（§3.3）：** (1) 规划器层语义重绑定恢复任务条件行为；(2) 稀疏可重试 `vla_act` 快速超过冻结基线；(3) 解析原语隔离非接触执行，LIBERO 族常在解析步完成成功谓词，厨房/双臂更多在接触相位收官。

**原语用量（附录 Table 18/19）：** LIBERO 上 `VLA_ACT` 仅占调用 **15.8%**（解析 **84.2%**）；RoboCasa365 **35.3%**；RoboTwin C2R **47.4%**——比例随 embodiment 变化，但定性分工稳定：解析管可复现几何与 staging，VLA 管难脚本化的局部分接触。

## 结论

**冻结 VLA 作接触原语、靠记忆增强编排吃掉分布外扰动，是比再训更强 backbone 更可复用的部署杠杆。**

1. **增益归因于 harness，不是权重** — LIBERO-Pro 82.4%（+38.6 pp）、RoboCasa365 55.4%（+25.4 pp）均在冻结后端上取得；分布内 LIBERO overall 96.0% 与 π_RLinf 95.3% 持平，说明 harness 不牺牲 in-distribution。
2. **固定原语库 + 可重试 `vla_act`** — 规划器只发 JSON，禁止部署期发明新原语；接触密集相位交给短 burst VLA，非接触结构用解析原语隔离。
3. **记忆要重绑定，不要重放坐标** — Task Specific Memory 存符号化轨迹骨架，Global Memory 存跨任务规则/失败模型；扰动场景从当前 RGB-D 重绑物体与位姿。
4. **零样本 Goal 不够** — Goal-T 79.0% / Goal-S 31.0%，位置交换更依赖 bootstrapped TSM 骨架；部署前先在参考种子上蒸馏记忆。
5. **与 ASPIRE / DreamSteer 分清粒度** — ASPIRE 扩张技能库，DreamSteer 做动作 chunk 预演，本文固定词汇、原语级 agentic 闭环；规划器与低层仍开环反馈，缺联合 RL；论文 §5 亦指出未来可与 ASPIRE 式技能发现互补。
6. **调用占比佐证非端到端** — LIBERO `VLA_ACT` 仅 15.8%、双臂 C2R 升至 47.4%；选型时按任务族估计「解析 vs 接触」预算，而不是默认全程 VLA。

## 与其他工作对比

| 维度 | Harness VLA | EmbodiedSkills | 微调更强 VLA backbone | ASPIRE（技能库扩张） | DreamSteer（动作 chunk 预演） |
|------|-------------|----------------|----------------------|----------------------|------------------------------|
| VLA 权重 | **冻结** `vla_act` | 任务适配 **π₀.₅**（可替换） | 端到端微调 | 技能库内策略 | **冻结** chunk 排序 |
| 高层 | LLM planner + **记忆** | Qwen3-VL + **runtime guard** | 无显式 agent | 技能发现 / code | WM 预演 |
| 技能词汇 | **固定**原语库 | **可执行 skill contract** | 端到端策略 | **扩张**技能库 | 不改原语 |
| 训练 | 记忆 bootstrap | **轨迹 SFT**（planner/verifier/VLA） | 全模型 FT | 技能扩张 | 无 FT |
| 分布外增益 | 编排 + 记忆 + 可重试接触 | 子目标 + verify + recover | 更强表征 / 数据 | 新技能覆盖 | WM 筛选 chunk |
| 代表基准 | LIBERO-Pro / C2R | RoboTwin 50 任务 / LIBERO | 分布内 LIBERO | 多技能 | 部署 steering |

## 局限与风险

- **误区：** 把 Harness VLA 当成「又训了一个更强 VLA」——增益来自 **harness + 记忆**，权重冻结。
- **误区：** 与 [ASPIRE](../methods/aspire.md) 混同——ASPIRE **扩张**可验证技能库；本文 **固定**原语词汇。
- [RoboHarness](./paper-robo-harness.md) — 编排 VLA/RL/TAMP 等异构策略并用 Memory Bridge 交接，区别于本页冻结 VLA 的原语 harness；其 v3 LIBERO-Plus 91.9% 与 LIBERO-LoHo 96.0% 必须按版本及任务协议解读，不能混用早期 v2 数值。（[来源复核归档](../../sources/papers/robo_harness_arxiv_2607_18060.md)）
- **局限：** 规划器与低层 VLA 仍是 **开环反馈**（论文 §5）；缺环境奖励 / 人类偏好的联合微调（指向 GRPO 等样本高效 RL）；稠密长程场景缺细粒度 caption 约束结构推理。
- **工程风险：** 依赖LLM端点、仿真资产与权重；2026-11-15已列出的RoboCasa/Franka支持与论文v3是不同发布时点。README的后续Astra/记忆批次成绩不能替换论文82.4%后仍声称同一协议。

## 关联页面

- [ReTrace：跨阶段失败归因](./paper-retrace-failure-attribution.md) — Table 2 直接以 Harness VLA 为真机学习效率对照基线，验证限量待测缓冲与幅度细化在跨阶段依赖任务上的收益。

- [Lento 1.0](./paper-lento-1.md)：复用 RPent 运行时的独立技术报告，不是 Harness VLA 的新论文版本。

- [VLA 纵深路线](../../roadmap/depth-vla.md)
- [具身测评纵深路线](../../roadmap/depth-embodied-eval.md)

- [VLA](../methods/vla.md) — 冻结策略作为接触原语的部署语境
- [行为树 × VLA 编排](../concepts/behavior-tree-vla-orchestration.md) — 确定性编排 vs agentic JSON 原语
- [ASPIRE](../methods/aspire.md) — code-as-policy + 技能库扩张对照
- [DreamSteer](./paper-dreamsteer-vla-deployment-steering.md) — 另一类零微调 VLA steering
- [EmbodiedSkills](./paper-embodiedskills.md) — guarded AgentLoop + 可训练 planner/verifier（arXiv:2609.01281）
- [RoboFoundry](./paper-robofoundry.md) — System-as-Policy 系统演化；LIBERO-PRO 同榜对照（arXiv:2609.32862）；2026-10-28 复核项目页已链官方仓库，三个评测代码仍待发布
- [RoboHarness](./paper-robo-harness.md) — 异构策略族编排 + Memory Bridge（勿与本页混名）
- [DeepSeek Harness](./deepseek-harness.md) — **同名不同物**：DeepSeek 的 LLM agent 运行时，不是冻结 VLA 编排
- [VLA 开源复现景观](../overview/vla-open-source-repro-landscape-2025.md) — RPent / RLinf 栈入口
- [Manipulation](../tasks/manipulation.md) — LIBERO / RoboCasa / RoboTwin 任务背景
- [LingBot-VLA](./lingbot-vla.md) — RoboTwin C2R 冻结后端
- [RLDX-1](./rldx-1.md) — RoboCasa365 冻结后端
- [EventVLA](./paper-eventvla-visual-evidence-memory.md) — 策略内记忆 vs harness 外置记忆

- [PEAR / Robot-Use RL](./paper-pear-robot-use-rl.md) — 仿真 RL 直接训练推理模型发出末端位姿命令；与本页冻结 VLA、依靠外部记忆和原语编排的 harness 路线形成对照。

## 推荐继续阅读

- [论文 PDF v3（arXiv:2607.08448v3）](https://arxiv.org/pdf/2607.08448v3)
- [项目页](https://harnessvla.github.io/)
- [RPent 仓库与 Quick Start](https://github.com/RLinf/RPent)
- [RPent 英文文档](https://rpent.readthedocs.io/en/latest/) / [中文文档](https://rpent.readthedocs.io/zh-cn/latest/)

## 参考来源

- [RoboHarness 原文与边界复核](../../sources/papers/robo_harness_arxiv_2607_18060.md)

- [Harness VLA 论文摘录](../../sources/papers/harness_vla_arxiv_2607_08448_full_reading_2026_11_15.md)
- [项目页归档](../../sources/sites/harnessvla-github-io.md)
- [RPent 仓库归档](../../sources/repos/rpent.md)

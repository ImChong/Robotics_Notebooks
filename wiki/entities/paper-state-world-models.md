---
type: entity
project_id: state-world-models
arxiv: "2610.26811"
project: https://ivg-yanranzhang.github.io/StateWorldModel/
code: https://github.com/Zhangyr2022/StateWorldModel
dataset: https://huggingface.co/datasets/Louis0411/StateWorldModel
tags: [paper, world-model, video-generation, benchmark, agent-infrastructure, tsinghua, gigaai]
status: complete
updated: 2026-12-28
summary: "用 Stateful Harness 将可执行规则与持久语义/空间状态演化同冻结视频渲染（MiniMax-H3）解耦，在反事实隐藏状态基准 WorldState-Bench 上将 PairFollow 从 32%/64% 提至 92%。"
original: ../../sources/papers/state-world-models-arxiv-2610-26811.md
sources:
  - ../../sources/papers/state-world-models-arxiv-2610-26811.md
  - ../../sources/sites/state-world-models.md
  - ../../sources/repos/state-world-models.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../methods/generative-world-models.md
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-agent-harness.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# State World Models：先执行规则，再生成像素

[arXiv:2610.26811v2](https://arxiv.org/abs/2610.26811) · [项目页](https://ivg-yanranzhang.github.io/StateWorldModel/) · [GitHub（Apache-2.0）](https://github.com/Zhangyr2022/StateWorldModel) · [WorldState-Bench（HF）](https://huggingface.co/datasets/Louis0411/StateWorldModel)

## 一句话定义

通过 `Stateful Harness` 把「隐藏状态与规则演化」交给类型化可执行程序与可编辑 3D 白模场景，冻结视频模型仅负责按结算结果渲染像素，并推出 50 组反事实双生对基准 `WorldState-Bench`。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DSL | Domain-Specific Language | 用于无歧义模拟隐藏状态规则与金标准结局的类型化规则语言 |
| I2V | Image-to-Video | 给定首帧与文本指令生成视频片段的模型形态 |
| Ref2VA | Reference-to-Video-Audio | MiniMax-H3 将首帧作为图像参考的渲染模式（Table 1 设置） |
| VLM | Vision-Language Model | 承担生成视频后状态校验与 WorldState-Bench 判定的视觉语言模型 |
| HUD | Heads-Up Display | 多轮交互演示中显式显示体力/关系/血量等持久状态的界面条 |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | State World Models: Execute the Rules, Generate the Pixels |
| 机构 | 清华大学（Tsinghua）、极佳视界（GigaAI） |
| 版本 | arXiv:2610.26811v1（2026-10-19）/ v2（2026-12-13） |
| 基准与后端 | `WorldState-Bench`（50 组双生对、49 隐藏变量、21 主题）；冻结 MiniMax-H3 + Qwen3.8-27B-VL |
| 开源状态 | **已开源（Apache-2.0）**；含运行时、20 游戏 skin、基准与评测脚本、HF/ModelScope 数据集 |

## 为什么重要

交互式视频世界模型常能维持视觉连贯与视角漫游，却在结果依赖「画面外隐藏状态」（例如身上有无钥匙）时频繁违背规则——无包装视频模型甚至会在显式告知结局后仍混入被禁止的相反结局（MiniMax-H3 `PairStrict` 仅 4%）。

## 核心原理

1. **Stage 0 世界构建**：编程智能体将文字世界描述编译为类型化规则程序 $R$（语义状态 $z_t$、动作、规则守卫、事件与目标）；前馈几何模型从首帧 $f_0$ 估计 3D 物体包围盒构建可编辑白模场景 $u_0$（clay model）。
2. **Stage 1 闭环回合演化**：每轮用户选动作 $a_t$ → 执行确定性规则 $\tau_R(s_t, a_t) \to (\bar{z}_{t+1}, \epsilon_t, e_t)$ → 编辑 3D 空间布局 $\bar{u}_{t+1}$ → 神经叙述内核输出经规则门控 $\mathcal{G}$ 校验限制在合法集合 $\mathcal{A}_\tau(s,a)$ 内 → `VisualScript` 编译器输出文本指令 $p_t$ 及可选空间预览视频 $r_t$ → 冻结 MiniMax-H3 渲染 $v_{t+1}$ → VLM $O_\psi$ 审查视频并由 $U_R$ 仅采纳合法状态更新（渲染违背规则时记录不一致并保留规则真值）。
3. **WorldState-Bench 反事实双生协议**：50 对 A/B 样本共享完全相同的 FLUX.2 首帧、动作与规则，仅单一隐藏变量 $z_A \neq z_B$ 不同。指标涵盖单段 `EndFollow`/`CntAbsent`/`Strict` 与成对 `PairFollow`/`PairStrict`/`TwinContrast`。

## 流程总览

```mermaid
flowchart TD
  DESC["世界描述与首帧 f_0"] --> S0["Stage 0：编程智能体生成规则 R 与 3D 白模 u_0"]
  S0 --> RULE["Stage 1：规则结算 τ_R(s_t, a_t) → (z̄, ε, e_t)"]
  RULE --> COMP["VisualScript 编译 p_t + 可选空间预览 r_t"]
  COMP --> VID["冻结 MiniMax-H3 渲染片段 v_{t+1}"]
  VID --> VLM["VLM O_ψ 审查并经 U_R 合法回写 s_{t+1}"]
  VLM --> RULE
```

## 源码运行时序图

对齐开源仓 `Zhangyr2022/StateWorldModel` 的 `agentic_game/evaluation/run_cases.py`（Table 1 复现入口，支持 `--stage all --ref2va` 或无 GPU 干跑 `--renderer fake --judge heuristic`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as evaluation.run_cases
    participant DS as casebench.dataset
    participant H as headless/GameLoop
    participant PC as VisualScript/PromptCompiler
    participant H3 as h3-a800 Ref2VA/I2V 服务
    participant J as Qwen3.8-27B-VL JudgeFleet
    participant R as casebench.report
    CLI->>DS: load_cases(worldstate_bench/data/cases)
    CLI->>H: run_headless 自洽检查
    CLI->>PC: --prompt-mode framework 编译双生 A/B 提示
    PC->>H3: render_twin(input.png, prompt, seed=0)
    H3-->>CLI: 100 段 5s MP4 片段
    CLI->>J: 3fps 采样帧 + 固定选择题 (不含隐藏值/规则)
    J-->>CLI: verdicts JSON
    CLI->>R: aggregate 计算 PairFollow/PairStrict/TwinContrast
    R-->>CLI: metrics.json / report.md
```

复现关键路径：无 GPU 时运行 `cd agentic_game && python download_assets.py && python3 run_demo.py --game duel_oracle_machine_epic --renderer fake --agent auto --turns 3` 验证规则内核；Table 1 完整复现需 8×A800（先停常驻服务释放显存再执行 `python3 -m evaluation.run_cases --stage all --ref2va`）。

## 实验与评测

- **WorldState-Bench（50 对 / 100 片段，Qwen3.8-27B-VL 判定）**：
  - **Rule-only 探测**：11 个无包装后端最高 `PairFollow` 仅 **32%**（Wan2.2 A14B、MiniMax-H3），`PairStrict` 最高 14%（Wan2.2）、MiniMax-H3 为 0%。
  - **Rule+end 探测（直接给结局）**：MiniMax-H3 `EndFollow` 82%、`PairFollow` 64%，但 `CntAbsent` 仅 30%、`PairStrict` 仅 **4%**。
  - **Stateful Harness（同一冻结 MiniMax-H3）**：`EndFollow` **96%**、`PairFollow` **92%**、`TwinContrast` **96%**、`CntAbsent` **98%**、`PairStrict` **90%**。
- **人审与外部 WBench**：盲评胜率 98%（对 MiniMax-H3/Wan2.2 96%，对 AlayaWorld/Echo-WM 100%）；WBench 导航分割总体由 74.7（裸 H3）升至 **79.0**（全分割 74.2→77.9），交互分达 77.7。
- **多轮跨题材**：零重训在同一权重上跑通城镇探索（15 步）、恋爱叙事（29 轮）、回合制决斗（11 轮）。

## 与其他工作对比

- 相比 **Code World Model / PWM**：本工作无需训练专用引擎或微调渲染器，仅换一个类型化 JSON/规则定义即可零样本实例化新世界。
- 相比裸视频世界模型：明确指出「仅靠提示告知结局」仍无法抑制禁止结局泄漏（`PairStrict` 4% vs 90%），规则结算必须在渲染前完成。

## 工程实践

- **重要陷阱**：若把白模预览视频直接喂给裸文本协议而不指明「这是布局预览参考」，生成视频会出现明显白模质感污染（WBench 总分由 74.2 跌至 67.1），必须在 `VisualScript` 中显式标注参考角色。
- **硬件分层**：规则结算、20 个 JSON skin 与单测纯 CPU 可跑；真实 MiniMax-H3 渲染约需 230 GB 磁盘权重与 4–8×A800-80GB（单轮 480p 约 16–40 s）。

## 局限与风险

- 仅是回合制视频交互验证，尚未接入连续毫秒级机器人物理控制环（但架构思路可直接类比具身 Harness）。
- 尽管 `PairStrict` 达 90%，仍有约 10% 双生对存在渲染违背或禁止结局渗入，系统通过记录不一致并保住规则真值避免状态污染，但视觉体验仍受冻结视频模型上限制约。
- 论文首版提交于 2026-10-19（v2 2026-12-13），并非 12 月下旬首发的全新工作。

## 结论

**一句话总判：让视频模型既当「物理/规则裁判」又当「渲染引擎」是结构性错配；把隐藏状态演化剥离到确定性 Harness 中，冻结权重即可把规则一致性从 4% 拉到 90%。**

1. **同时看 `PairFollow` 和 `PairStrict`**：单段高分或未出现禁画都不代表懂规则，双生反事实配对才能戳穿惯性先验。
2. **渲染失败绝不回滚真值状态**：以规则结算为准，视觉模型只是「有噪声的显示屏」。
3. **空间预览视频必须配语义声明**：否则几何参考会污染外观纹理。
4. **工程复现门槛友好**：先用 `--renderer fake --judge heuristic` 在 CPU 跑通全链路再上 8×A800。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [State World Models 论文全文归档（arXiv:2610.26811）](../../sources/papers/state-world-models-arxiv-2610-26811.md)
- [官方项目页归档](../../sources/sites/state-world-models.md)
- [官方开源仓归档（Apache-2.0）](../../sources/repos/state-world-models.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [arXiv 原文 v2](https://arxiv.org/abs/2610.26811)
- [GitHub 官方仓库](https://github.com/Zhangyr2022/StateWorldModel)

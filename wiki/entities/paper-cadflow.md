---
type: entity
project_id: cadflow
tags:
  - paper
  - cad
  - benchmark
  - evaluation
  - multimodal-agents
  - freecad
  - kicad
  - mcp
  - cuhk
  - alibaba
  - zju
  - usyd
  - fudan
topic: [evaluation, ai-agents]
status: complete
updated: 2026-12-31
arxiv: "2612.41332"
project: https://cadflowbench.github.io/
code: https://github.com/wangyuchi369/CADFlow_Bench
dataset: https://huggingface.co/datasets/YuchiWang/CADFlow_Bench
summary: "CADFlow（arXiv:2612.41332）：跨机械、建筑、土木、厂房布局与电路/PCB 的 130 项原生 CAD 工作流基准，采用程序化硬检查 + 独立裁判智能体双轨评分；GPT-6 Astra 最高 71.93/100（12 模型中 8 个 < 50），且接口消融证明原生 MCP/Python 远优于纯 CadQuery 与纯 GUI。"
related:
  - ../concepts/text-to-cad.md
  - ./paper-parametric-cad-bench-v3.md
  - ./freecad.md
  - ./freecad-mcp.md
  - ./kicad.md
  - ./cad-1000-hours-dataset.md
  - ./zero-to-cad.md
  - ./cad-skills.md
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/parametric-cad-workflow.md
sources:
  - ../../sources/papers/cadflow_arxiv_2612_41332.md
  - ../../sources/repos/cadflow-bench.md
  - ../../sources/sites/cadflowbench.md
  - ../../sources/blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md
original:
  - ../../sources/papers/cadflow_arxiv_2612_41332.md
---

# CADFlow（专业 CAD 工作流多模态智能体基准）

**CADFlow**（*Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows*，[arXiv:2612.41332](https://arxiv.org/abs/2612.41332)，2026-12-24）由 **香港中文大学 MMLab、阿里巴巴 Token Foundry、浙江大学、悉尼大学与复旦大学** 联合发布。它包含 **130 项**跨五大工程领域的完整原生 CAD 委托任务（118 题 **FreeCAD** + 12 题 **KiCad**，中英各 65 题），通过 **340 条程序化确定性检查 + 4,833 条独立裁判智能体检查** 对功能正确性、工程质量与视觉质量做双轨评分，并配套 MIT 开源评测仓与 CC BY 4.0 数据集。

## 一句话定义

**把 CAD 评测从「单零件脚本生成」推进到「多阶段原生工程交付」：用 130 项因果耦合的 FreeCAD/KiCad 工作流与双轨乘性计分，检验多模态智能体能否在长程工具调用中守住装配、导出与制造约束。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 计算机辅助设计；本文聚焦原生参数化工程文件（`.FCStd` 与 KiCad 工程） |
| PCB | Printed Circuit Board | 印制电路板；CADFlow 五大领域之一，共 12 道 KiCad 9 任务 |
| MCP | Model Context Protocol | 模型上下文协议；本文通过 FreeCAD MCP + Python 向智能体暴露原生建模与截图接口 |
| ERC / DRC | Electrical / Design Rule Check | KiCad 原理图电气规则检查与 PCB 设计规则检查 |
| MLLM | Multimodal Large Language Model | 多模态大语言模型；本文评测 12 个前沿模型作为工程智能体 |
| BOM | Bill of Materials | 物料清单；部分任务要求的辅助交付物之一 |
| MAD | Mean Absolute Difference | 平均绝对差；用于衡量独立裁判重复评分波动 |

## 为什么重要

- **补上「孤立操作」与「真实项目」的断层**：早期基准（DeepCAD、Text2CAD、BenchCAD 等）多测单零件或孤立编辑，而真实工程里上游结构承诺会约束下游装配、机构运动与交付物导出。
- **量化「接口层」到底值多少分**：同一模型（GPT-6.1 Sol）固定下游判据，在原生 FreeCAD MCP+Python 上得 **68.41**，切到纯 CadQuery 掉到 **51.80**，切到纯 GUI 截图键鼠更是掉到 **42.98**——说明**模型选型与接口开放必须分开验收**。
- **暴露「外观像样 ≠ 功能可用」**：12 模型中 **8 个总分 < 50**，且功能完成度（`Fun.`）波动远大于工程质量（`Eng.`）与视觉质量（`Vis.`）；有 38 份交付物质量分 ≥ 75 却因关键功能失败导致 `Fun. < 60`。
- **对机器人研发的直接意义**：机器人机械支架、传感器转接、夹具与驱动板同时横跨 **FreeCAD 机械装配**与 **KiCad PCB 布局**；CADFlow 的能力拆解直接揭示智能体在**干涉检查、导出交付、制造与可维护性**上的真实短板。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | 香港中文大学（CUHK）MMLab；阿里巴巴（Alibaba Token Foundry）；浙江大学（Zhejiang University）；悉尼大学（University of Sydney）；复旦大学（Fudan University） |
| 作者 | Yuchi Wang, Xinyu Fang, Rongyao Fang, Tiancheng Gu, Weihao Yu, Xilin Wei, Yizhou Wang, Dayiheng Liu, Hongsheng Li, Shuai Bai |
| arXiv | [2612.41332v1](https://arxiv.org/abs/2612.41332)（2026-12-24，cs.CL） |
| 项目页 | <https://cadflowbench.github.io/> |
| 代码 / 开源 | **已开源**：[wangyuchi369/CADFlow_Bench](https://github.com/wangyuchi369/CADFlow_Bench)（MIT，核验提交 `968b13a`） |
| 数据集 | **已开源**：[YuchiWang/CADFlow_Bench](https://huggingface.co/datasets/YuchiWang/CADFlow_Bench)（CC BY 4.0，130 题 / 5,173 条检查项） |
| 任务规模 | 130 题（机械与产品 63、建筑与室内 28、土木 14、厂房与设施布局 13、电路与 PCB 12）；22 子域；中英各 65 题 |
| 原生环境 | FreeCAD v1.1.3（118 题）· KiCad 9（12 题）· Harbor 0.23.0 |
| 上下文来源 | 内部工程资产 + 公开资料改编（含 VriMech、[Zero-to-CAD 1M](./zero-to-cad.md)、[CAD 1000 Hours](./cad-1000-hours-dataset.md) 启发）+ 参数化生成器 |

## 核心原理

### 流程总览

```mermaid
flowchart TB
  DM["设计矩阵逆向采样<br/>领域 / 语言 / 格式 / 操作 / 输入"] --> BRIEF["核心变更 δ_t 需求书<br/>专家审查因果耦合"]
  BRIEF --> INST["公开任务包 (q_t, A_t)<br/>原生工程 / 图纸 / 表格 / ECAD 库"]
  BRIEF --> CHK["私有检查清单 C_t (5,173 项)<br/>Fun. 3,867 / Eng. 638 / Vis. 668"]
  INST --> AGT["被测智能体 (FreeCAD / KiCad)<br/>MCP 工具 + Python 迭代建模"]
  AGT --> DEL["交付包 D_t = (P_t, X_t)<br/>原生工程 + STEP/DXF/Gerber/BOM"]
  DEL --> PROG["程序化硬校验 (340 项)<br/>可读性 / 几何 / 网表与 SVG 探针"]
  DEL --> JUDGE["独立裁判智能体 (4,833 项)<br/>复制副本测试参数更新与干涉"]
  CHK --> PROG
  CHK --> JUDGE
  PROG --> AGG["层次乘性计分<br/>S = (F'/100) × (E'+V')/2"]
  JUDGE --> AGG
```

### 关键机制

1. **防多样性坍缩与因果耦合**：先在 $(d_t, \ell_t, f_t, \mathbf{o}_t, \mathbf{a}_t)$ 设计矩阵中做拒绝采样，再围绕一个核心设计变更 $\delta_t$ 编排操作链 $\omega_{t,1} \to \dots \to \omega_{t,K_t}$，经领域专家剔除可绕过中间约束的捷径。
2. **合取功能单元与乘性耦合**：3,867 条 `Fun.` 检查项被分组为 **1,085 个功能单元**，单元内取逻辑乘积 $\prod y_{tk}$（所有条件同时满足才得分）；`Eng.` 与 `Vis.` 按 0–3 锚定量表打分；关键项（critical）失格或低于 2 分时，该维度封顶 60。最终总分 $S_t = (F'_t / 100) \cdot (E'_t + V'_t)/2$，避免「外表精致但功能失效」拉高均分。
3. **双轨隔离与证据保全**：119/130 题含多模态辅助材料，其中 43 题基于既有原生 CAD 工程做修改扩建。评分阶段严禁裁判直接修改原始提交，必须在工作副本上测参数联动与极端行程干涉（如旋转紧固件与定位销干涉、排水口被地形实体埋没等）。

## 源码运行时序图

以下时序严格对齐开源仓库 `wangyuchi369/CADFlow_Bench@968b13a` 中的 `examples/evaluate.py`、`cadflow/cli.py`、`cadflow/evaluate.py`、`cadflow/mcp.py` 与 `cadflow/scoring/programmatic.py`：

```mermaid
sequenceDiagram
  autonumber
  participant CLI as examples/evaluate.py
  participant DS as cadflow/dataset.py
  participant H as Harbor 0.23.0 (Docker)
  participant MCP as cadflow/mcp.py<br/>(cadflow-freecad)
  participant EV as cadflow/evaluate.py
  participant PRG as scoring/programmatic.py
  participant J as 独立视觉裁判<br/>(Codex + judge_model)

  CLI->>DS: verify(dataset) 校验 130 题与 5,173 条准则
  CLI->>H: export(..., stage="generate") + harbor run
  loop 生成阶段迭代
    H->>MCP: JSON-RPC tools/call (execute_code, image_path?)
    MCP-->>H: stdout/stderr + 可选 PNG (<=20 MiB)
  end
  H-->>CLI: 收集 artifacts/workspace/output 与 export.json 收据
  CLI->>EV: export(..., stage="judge", candidate=output)
  CLI->>H: harbor run (judge container)
  H->>EV: accept(work, rpc, kicad_cli)
  EV->>PRG: run_checks() 做 SHA-256 清单与 .FCStd/KiCad 预检
  PRG-->>EV: 写入 evidence/programmatic/report.json
  H->>J: 按 JUDGE_POLICY 核验剩余项
  J->>EV: record(work, verdict) 冻结证据入 ledger/
  EV->>EV: score(work) 校验 candidate_id 并计算 observed/strict
  EV-->>CLI: result.json (score_100, status, rubric_coverage)
  CLI->>EV: aggregate(results, planned) 更新 summary.json
```

关键复现路径：`pip install -e '.[harbor]' huggingface_hub` → `hf download YuchiWang/CADFlow_Bench` → `cadflow verify` → `docker build -t cadflow-tools:1.0 .` → `python examples/evaluate.py --model ... --judge-model ... --task-id cf_0001 --output runs/pilot`。若使用自定义 Agent，可先跑 `cadflow prepare` 导出公开工作区，再通过 `--submissions` 仅执行独立裁判阶段。

## 工程实践

- **采购与选型验收分离**：参考论文 Table 2 的设计，企业评估 AI-CAD 工具时应先固定接口换模型，再固定模型换接入层（原生 API / MCP vs 无历史脚本 vs GUI），避免把接口红利误判成基模能力。
- **关注证据覆盖率与缺失计分**：`summary.json` 同时输出 `positive_mean` 与 `zero_included_mean` 及 `planned/scored/positive/zero/missing`；单题 `result.json` 若存在未裁定关键项或全未评估维度，`score_100` 会保留为 `null` 而非强行补零。
- **本地运行前提**：仓库不含模型权重，需自备 Docker、Harbor 与模型 API（支持通过 `JUDGE_OPENAI_BASE_URL` / `JUDGE_OPENAI_API_KEY` 将被测模型与裁判模型拆分到不同供应商）。
- **与机器人工程栈衔接**：`cf_*` 任务的交付物契约（原生工程 + `model.step` + `parts.csv` + 证据视图）可作为 [Parametric CAD Workflow](../methods/parametric-cad-workflow.md) 的验收模板；对机器人仿真而言，通过 CADFlow 级检查仍须再补惯量、碰撞凸包与关节零位核验。

## 实验与评测

### 主榜单（Table 1，全量 130 题，最高推理档，12h / 500 轮）

| 模型 | Harness | 总分 ↑ | Fun. ↑ | Eng. ↑ | Vis. ↑ | 均轮次 | Tokens (M) | 工具调用 |
|------|---------|-------:|-------:|-------:|-------:|-------:|-----------:|---------:|
| **GPT-6 Astra** | Codex CLI | **71.93** | **94.42** | **77.52** | 74.47 | 88.4 | 9.12 | 99.4 |
| GPT-6.1 Sol | Codex CLI | 69.22 | 91.77 | 76.91 | 72.54 | 101.5 | 11.04 | 114.7 |
| Claude Opus 5.5 | Claude Code | 66.11 | 86.10 | 75.05 | **74.63** | 163.6 | 44.37 | 193.4 |
| Claude Fable 5.1 | Claude Code | 52.42 | 74.96 | 68.03 | 70.78 | 76.6 | 8.64 | 105.2 |
| Gemini 4 Carbon | Claude Code | 46.25 | 67.42 | 63.21 | 72.39 | 73.1 | 6.72 | 110.0 |
| Kimi K3.1 Pro | Claude Code | 43.02 | 64.68 | 61.03 | 68.72 | 133.2 | 13.62 | 179.1 |
| DeepSeek-V4.1-Flash | Claude Code | 37.60 | 58.62 | 59.69 | 67.07 | 296.9 | 32.64 | 318.2 |
| Hy4 | Claude Code | 30.44 | 50.14 | 54.30 | 64.88 | 120.4 | 13.02 | 126.8 |
| Gemini 4 Argon | Claude Code | 28.30 | 46.24 | 53.78 | 65.83 | **41.2** | **3.80** | **59.6** |
| Qwen3.8-Max | Claude Code | 25.67 | 43.32 | 53.67 | 62.03 | 117.5 | 12.66 | 134.5 |
| GLM-5.3-Flash | Claude Code | 22.98 | 40.09 | 49.75 | 60.65 | 176.9 | 19.57 | 198.8 |
| Seed2.1 Pro | Claude Code | 11.67 | 24.61 | 40.58 | 48.67 | 245.5 | 24.58 | 278.1 |

### 细粒度能力、续作与接口消融

- **能力阶梯下降**（12 模型均值的合取功能单元通过率）：**Geometry & Layout 80.7%** → **Assembly & Connections 59.7%** → **Project Files & Exports 55.3%** → **Manufacturing & Maintenance 50.3%**。
- **领域差异**：12 模型平均分介于 40.6–45.7（Circuits & PCB 45.7、Plant & Facility 41.3、Civil 41.1、Architecture 40.6）；前十名都在 KiCad 电路任务上拿到最高分（GPT-6 Astra 82.26），说明网表与 ERC/DRC 提供清晰反馈信号，而末尾两模型（GLM-5.3-Flash 16.34、Seed2.1 Pro 5.01）常卡在板文件准入或未布线。
- **20 题子集工作流续作与接口消融（Table 2，仅评下游项）**：

| 模型 | 原生 MCP+Python 基线 | 干净中间状态续作 | 纯 CadQuery | 纯 GUI 截图键鼠 |
|------|---------------------:|-----------------:|------------:|----------------:|
| GPT-6.1 Sol | 68.41 | 69.94 (+1.53) | 51.80 (−16.61) | 42.98 (−25.43) |
| Qwen3.8-Max | 26.32 | 34.80 (+8.48) | 17.76 (−8.56) | 12.13 (−14.19) |

- **信度与稳健性**：10 位 CAD 专家评 100 份产物，整体 Pearson $r$ 专家间 **0.92**、裁判–专家 **0.74**（分项裁判–专家：`Fun.` 0.79、`Eng.` 0.73、`Vis.` 0.57）；裁判 3 次重复 Spearman $\rho = 0.97$、MAD = 1.35；全量 130 题 Harness 互换（Codex CLI vs Claude Code）差值仅 ~1 分（GPT-6 Astra 71.93 vs 70.85；Opus 5.5 65.24 vs 66.11）。

## 与其他工作对比

| 基准 | 覆盖领域与宿主 | 交互接口 | 评测机制 | 相对 CADFlow 的定位差异 |
|------|----------------|----------|----------|------------------------|
| **CADFlow**（本页） | 5 领域 130 题（FreeCAD + KiCad） | 原生 MCP + Python | 程序化硬检查 + 独立裁判智能体双轨乘性计分 | 强调整体工程委托、多阶段因果耦合与原生工程交付 |
| [Parametric CAD Bench v3](./paper-parametric-cad-bench-v3.md) | 机械单实体 100 题（FreeCAD） | 容器内 FreeCAD 脚本 | 确定性几何相似度 + 规范一致性调和平均（无 LLM 裁判） | 可完全离线确定性复现，但不测装配、KiCad 与多领域 |
| [CAD 1000 Hours](./cad-1000-hours-dataset.md) | 桌面 CAD 计算机使用语料 | 录屏与键鼠轨迹 | 语料数据集而非闭环评分基准 | 为 CADFlow 21 题提供高层场景启发，但参数与契约由 CADFlow 重建 |
| BenchCAD / CADBench | 工业零件（以 CadQuery 为主） | 代码执行 / 工具调用 | 几何相似度或代码检查 | 偏重零件代码合成与几何还原，不要求原生特征树与工程交付包 |
| CADWorld | 长程 FreeCAD 工作流 | 纯 GUI 截图键鼠 | 交互式任务完成度 | 测图形界面操作能力；CADFlow 消融证实 GUI 明显耦合操作噪声 |

## 结论

**一句话总判：2026 年底前沿多模态智能体已经能「画出像样的第一版几何」（80.7%），但离独立交付专业 CAD 工程（装配 59.7%、导出 55.3%、制造维护 50.3%）仍有明显代差，且工具接口选择与长程状态保持比盲目堆 token 更决定产出。**

1. **先开原生接口再谈换模型** — 固定 GPT-6.1 Sol，原生 MCP+Python 比纯 GUI 高 **25.43 分**、比纯 CadQuery 高 **16.61 分**；用纯屏幕点击测 CAD 会严重低估模型能力，也会放大误差传播。
2. **区分「跑通/好看」与「能用」** — 乘性总分与合取功能单元最能拉开真实差距；38 份交付物视觉与工程质量达 75+ 却在关键功能上失格。
3. **高 token 消耗不等于高分** — GPT-6 Astra 以 9.12M tokens 拿下 71.93，Opus 5.5 消耗 4.9× token（44.37M）反而低 5.82 分；DeepSeek-V4.1-Flash 平均 318.2 次工具调用仅得 37.60。
4. **长程漂移可通过阶段检查点缓解** — 给定干净中间工程续作，Qwen3.8-Max 提升 **+8.48 分**、GPT-6.1 Sol 提升 **+1.53 分**；工程落地宜拆段设置人工/程序化闸门。
5. **显式规则检查器是巨大助推** — 前十名均在 KiCad 电路任务拿到最高领域分，提示 ERC/DRC/干涉检测等确定性反馈能显著提升闭环成功率。
6. **把裁判当「可审计协评」而非黑盒真值** — 裁判–专家整体相关性 0.74 且存在 ±1.35 分重复波动，但对细微实体干涉（如 4.90 mm³ 碰撞、地形埋没排水口）比纯渲染截图更可靠。

## 局限与风险

- **裁判依赖闭源前沿模型**：4,833 条检查项由独立 GPT-6 Astra 裁判执行（单题上限 6h / 300 轮），完整复现成本较高，且跨家族裁判（Fig. 10）虽保持排序一致，绝对分值仍存在校准偏移。
- **基准构建自身使用 LLM 辅助**：论文 LLM Usage Statement 披露使用了 GPT-6 Astra、GPT-6.1 Sol 与 Opus 5.5 辅助拟稿与校验，虽经 10 位专家双盲抽检验证（100 份产物），仍需留意潜在的分布偏好。
- **开源软件边界**：使用 FreeCAD / KiCad，不等同于商业软件（SolidWorks、CATIA、Siemens NX、Altium）的企业级 PLM 协同、GD&T 注解体系与产线 DFM 签核。
- **单次采样为主**：全量 130 题主表为每题单次运行；仅 20 题子集做了 3 次重复稳定性验证（范围约 1.94–2.35 分）。

## 关联页面

- [文字生成 CAD（Text-to-CAD）](../concepts/text-to-cad.md) — 上游范式、脚本 CAD 与商业宿主谱系
- [Parametric CAD Bench v3](./paper-parametric-cad-bench-v3.md) — 同期的确定性 FreeCAD 三工作流基准
- [FreeCAD](./freecad.md) · [FreeCAD MCP](./freecad-mcp.md) · [KiCad](./kicad.md) — 基准直接依赖的两大开源宿主与 MCP 桥接
- [CAD 1000 Hours](./cad-1000-hours-dataset.md) · [Zero-to-CAD](./zero-to-cad.md) — 论文引用的公开参考数据来源
- [CAD Skills](./cad-skills.md) — 面向制造的 Agent Skills 参考链
- [参数化 CAD 建模流程](../methods/parametric-cad-workflow.md) · [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md) — 方法论框架
- [机器人建模与数字孪生纵深路线](../../roadmap/depth-robot-modeling-digital-twin.md) — Stage 1 面向仿真的 CAD 准备与 AI 建模边界

## 参考来源

- [CADFlow 论文全文归档（arXiv:2612.41332v1）](../../sources/papers/cadflow_arxiv_2612_41332.md)
- [wangyuchi369/CADFlow_Bench 仓库归档](../../sources/repos/cadflow-bench.md)
- [CADFlow 项目页归档](../../sources/sites/cadflowbench.md)
- [泊松比《2026 全球 AI-CAD 年终盘点！》（二手线索归档）](../../sources/blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md)

## 推荐继续阅读

- [arXiv:2612.41332 论文原文（HTML）](https://arxiv.org/html/2612.41332v1)
- [CADFlow 官方代码仓（MIT）](https://github.com/wangyuchi369/CADFlow_Bench)
- [CADFlow_Bench 数据集（Hugging Face）](https://huggingface.co/datasets/YuchiWang/CADFlow_Bench)
- [CADFlow 项目主页](https://cadflowbench.github.io/)

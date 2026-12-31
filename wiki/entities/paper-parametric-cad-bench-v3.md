---
type: entity
project_id: parametric-cad-bench-v3
tags:
  - paper
  - cad
  - benchmark
  - evaluation
  - freecad
  - engineering-drawings
  - parametric-cad
  - multimodal-agents
topic: [evaluation, ai-agents]
status: complete
updated: 2026-12-31
arxiv: "2611.02659"
project: https://cadbench.ai/
code: https://github.com/gNucleus-AI/freecad-validator
dataset: https://hub.harborframework.com/datasets/gnucleus-ai/cad-bench/v3
summary: "Parametric CAD Bench v3（arXiv:2611.02659，gNucleus AI）：100 题原生参数化 FreeCAD 基准（文生 30 / 建后再改 30 / 工程图重建 40），用无 LLM 确定性验证器组合几何相似度与规范一致性；Opus 5→5.5 总分增量约 87% 来自看图重建，但建后再改尚未验证特征树继承。"
related:
  - ../concepts/text-to-cad.md
  - ./paper-cadflow.md
  - ./freecad.md
  - ./freecad-mcp.md
  - ./paper-pointer-cad-v2.md
  - ../comparisons/pdf-engineering-drawing-pmi-ocr-vlm.md
  - ../methods/parametric-cad-workflow.md
  - ../methods/ai-benchmark-evaluation.md
sources:
  - ../../sources/papers/parametric_cad_bench_v3_arxiv_2611_02659.md
  - ../../sources/repos/freecad-validator.md
  - ../../sources/sites/cadbench-ai.md
  - ../../sources/blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md
original:
  - ../../sources/papers/parametric_cad_bench_v3_arxiv_2611_02659.md
---

# Parametric CAD Bench v3（原生参数化 CAD 智能体基准）

**Parametric CAD Bench v3**（*Evaluating Agentic Parametric CAD Authoring from Text and Engineering Drawings*，[arXiv:2611.02659](https://arxiv.org/abs/2611.02659)，2026-11-02）由 **gNucleus AI**（Mei Chen, Yu Xia, Haipeng Mao）发布。它在锁定版本的 **FreeCAD 1.1.0 + Harbor 0.23.0** 沙箱中评估 **13 个 model–agent 完整系统** 完成 **100 道**原生单实体参数化建模任务（文生创建 30 + 建后再改 30 + 工程图重建 40），并用开源、无 LLM 的确定性验证器 `gnucleus-freecad-validator` 计算几何相似度与规范一致性的调和平均奖励。

## 一句话定义

**用固定版本 FreeCAD 文档与确定性几何/规范双轴校验，衡量完整「模型 + 智能体框架」系统从文本与二维工程图构造可编辑参数化零件的能力。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 计算机辅助设计；本文要求原生 `PartDesign::Body` FreeCAD `.FCStd` 文档 |
| OCCT | Open CASCADE Technology | FreeCAD 底层几何内核；注意 dmg 与 conda-forge 携带不同 OCCT 构建版本 |
| B-rep | Boundary Representation | 边界表示；以精确曲面与拓扑关系描述实体，区别于三角网格 |
| OBB | Oriented Bounding Box | 有向包围盒；v2 打分器以 OCCT 原生 OBB 误差 ≥ 10% 作硬门控 |
| ICP | Iterative Closest Point | 迭代最近点配准；本文用于面心点云空间对齐打分 |
| FEM / FEA | Finite Element Method / Analysis | 有限元分析；开源验证器新版本另含 CalculiX FEM 评分，但不在 v3 论文范围内 |

## 为什么重要

- **揭示「进度不均衡」的真实分布**：Claude Code 上 Opus 5 → 5.5 总分升 +10.18 pp，但按 30/30/40 权重计算**约 87% 的增量来自看图重建（Image-to-CAD +22.02 pp）**，建后再改仅 +3.17 pp。
- **区分「代码跑通」与「特征/尺寸达标」**：1,300 次试验中 393 次零分（30.23%），其中绝大多数（326 + 33 = 359 次）死于**几何或参数规范校验**而非执行崩溃异常（23 次）。
- **完全确定性、无 LLM 裁判偏差**：`freecad-validator` 开源（Apache-2.0）、无需 GPU 或 API 费用，可作为本地 CI 回归工具直接复用。
- **明确点出评测本身的关键盲区**：论文诚实披露 Create-and-Edit **只检验两份产物而不证明复用特征树**，避免产业界误把「改后形状对了」等同「保留了设计意图」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 机构 | gNucleus AI, Inc. |
| 作者 | Mei Chen, Yu Xia, Haipeng Mao |
| arXiv | [2611.02659v1](https://arxiv.org/abs/2611.02659)（2026-11-02，cs.AI；榜单快照 2026-09-24） |
| 项目页 | <https://cadbench.ai/> |
| 任务集与日志 | **已开源**：[gnucleus-ai/cad-bench v3](https://hub.harborframework.com/datasets/gnucleus-ai/cad-bench/v3)（Apache-2.0，摘要 `sha256:8a7867...`） |
| 代码（验证器） | **已开源**：[gNucleus-AI/freecad-validator](https://github.com/gNucleus-AI/freecad-validator)（Apache-2.0；论文固定 `v0.6.0` / `2a5d67f`，核验 HEAD `e4c4212` / `v0.11.0`） |
| 任务构成 | 100 题 = Text-to-CAD Creation（30）+ Create-and-Edit（30）+ Image-to-CAD（40，纯工程图输入） |
| 固定环境 | FreeCAD 1.1.0 · Harbor 0.23.0 · task schema 1.3 · `gnucleus-freecad-validator` 0.6.0 (v2 scorer) |
| 衍生贡献 | 向 Terminal-Bench 3.0/4.0 贡献 3 个任务：`freecad-impeller`、`freecad-spring-clip`、`freecad-platform-drawing` |

## 核心原理

### 流程总览

```mermaid
flowchart LR
  IN["任务输入<br/>文本规格 / 修改指令 / 2D 工程图"] --> ENV["隔离 Harbor 沙箱<br/>FreeCAD 1.1.0"]
  ENV --> OUT["产物契约<br/>/app/answer.py + .FCStd<br/>(Create-and-Edit 含 base & edit)"]
  OUT --> GEO["几何相似度 g<br/>OBB 硬门控 + 面积/体积/惯量<br/>× (0.50 + 0.50 × 面心 ICP)"]
  OUT --> SPEC["规范一致性 s<br/>param_check.py + 几何绑定<br/>失效预算 10, 容差 1%"]
  GEO --> HARM["调和平均 H(g, s)<br/>Create-and-Edit 嵌套 H(H_base, H_target)"]
  SPEC --> HARM
  HARM --> SCORE["总分 S = 0.30 Create<br/>+ 0.30 Edit + 0.40 Image"]
```

### 关键机制

1. **三类工作流**：Creation（30 题，参考均值 5.20 特征）与 Create-and-Edit（30 题，基体 2.47 → 目标 5.60 特征）提供精确参数表；Image-to-CAD（40 题，均值 9.08 特征）仅给带尺寸标注的二维工程图。
2. **几何硬门控 + 面心 ICP**：结构门控要求单一非空 `PartDesign::Body` 且为原生特征（拒绝烘焙静态 Shape）；v2 要求 OCCT OBB 最大相对误差 < 10%、面数 ≤ 5,000、面/顶点数差异 ≤ 50%。通过后以表面类型（0.05）、体积（0.175）、表面积（0.175）、归一化主转动惯量（0.10）计算 $p$，再乘 $(0.50 + 0.50 q_{\mathrm{ICP}})$。
3. **规范失效预算（Failure Budget = 10）**：$s = \max(0, 1 - f / \min(n, 10))$，参数 ≥ 10 时每失败 1 个扣 0.1，防止参数表很大的零件（如 86 参数桁架板 `freecad-2002df3ce7`）稀释局部尺寸错误。
4. **调和平均防偏科**：$H(g, s) = 2gs/(g+s)$，任一轴为 0 即总分归零；Create-and-Edit 嵌套为 $H(H_{\mathrm{base}}, H_{\mathrm{target}})$。

## 源码运行时序图

以下时序严格对齐验证器开源仓库 `gNucleus-AI/freecad-validator@e4c4212` 中的 `cli/main.py`、`validator.py`、`scorers/geometry_v2.py` 与 `scorers/spec_consistency_v2.py`：

```mermaid
sequenceDiagram
  autonumber
  participant CLI as cli/main.py<br/>(freecad-validator)
  participant VAL as validator.py<br/>(HeuristicValidator)
  participant GEO as scorers/geometry_v2.py<br/>(HeuristicGeometryScorerV2)
  participant OBB as comparators/occt_bbox.py<br/>+ icp.py
  participant SPEC as scorers/spec_consistency_v2.py<br/>(ConsistencyChecker)

  CLI->>VAL: 构造 Validator(scorer_version="v2", budget=10, combine="harmonic")
  CLI->>VAL: validate(candidate_fcstd, reference_fcstd, spec_json)
  VAL->>GEO: score(reference_fcstd, candidate_fcstd)
  GEO->>OBB: ensure_ocp_available() + AddOBB 硬门控 (>=10% 置零)
  GEO->>OBB: 计算面积/体积/主惯量 + 面心 ICP 对齐
  OBB-->>GEO: geometry_similarity ∈ [0, 1]
  GEO-->>VAL: geom_result
  VAL->>SPEC: score(spec_json, candidate_fcstd)
  SPEC->>SPEC: 加载可信 spec 目录 param_check.py 与 geometry_bindings
  SPEC-->>VAL: cad_spec_consistency ∈ [0, 1]
  VAL->>VAL: _combine(g, s, "harmonic") = 2gs / (g + s)
  VAL-->>CLI: ValidationResult (JSON / stdout)
```

关键复现路径：`pip install 'gnucleus-freecad-validator[v2]'`（或 conda 环境下安装 `freecad=1.1.0 ocp=7.9.3.1` 后无 extra 安装）→ `freecad-validator validate my_model.FCStd ground_truth.FCStd spec.json --json`。**切勿**把候选目录的 `param_check.py` 暴露给验证器；该脚本会在校验器进程内直接执行任意 Python。

## 工程实践

- **锁构建而非仅锁版本号**：FreeCAD 1.1.0 官方 dmg/AppImage 携带 **OCCT 7.8.1**，而 conda-forge `freecad=1.1.0` 携带 **OCCT 7.9.3**，两者都会报 `1.1.0 20260325`，但体积与面积测量可能漂移，须用 `Part.OCC_VERSION` 校验。
- **已知上游缺陷**：圆环体（torus）旋转时 OCCT `AddOBB` 非旋转不变，50/5 圆环旋转 75° 可产生 **10.468%** OBB 偏差而被 10% 硬门控误拒（仓库已写入回归测试记录）。
- **版本演进边界**：论文固定 `v0.6.0`；开源仓库已演进至 `v0.11.0`，新增 `fem-score`（FreeCAD + CalculiX 有限元结果重放与评分），**不属于** v3 论文榜单指标。
- **工程验收对照**：若将此框架用于内部零件测试，需额外检查**编辑前后的特征树依赖图**（确保不是删掉重画），并补充工程变更单（ECN）级装配合格测试。

## 实验与评测

### 2026-09-24 榜单核心结果（13 个 model–agent 系统，连续奖励均值 %）

| 系统（Agent + Model） | 总分 ↑ | Create (30) | Create-and-Edit (30) | Image-to-CAD (40) | 单分 API 成本 / 均耗时 |
|-----------------------|-------:|------------:|---------------------:|------------------:|------------------------|
| **Claude Code + Claude Opus 5.5** | **61.03** | 50.87 | 39.69 | **84.66** | 1.81× Astra / 32.51 min |
| mini-swe-agent + Claude Opus 5.5 | 57.96 | 42.79 | 41.38 | 81.77 | — |
| **Codex + GPT-6 Astra** | 56.87 | — | **44.37**（最高） | — | **$5.59/分**（最低） / **14.42 min** |
| Claude Code + Claude Fable 5.1 | 56.75 | **55.48**（最高） | — | — | ~3.3× Astra / 31.11 min |
| Claude Code + Claude Opus 5 | 50.86 | 49.48 | 36.52 | 62.64 | — |

### 关键配对与难度发现（Table 4–8）

- **Opus 5 → 5.5（固定 Claude Code，Table 4）**：总分 **+10.18 pp**（95% CI 5.22–15.13 pp）；Image-to-CAD **+22.02 pp**（22 胜 / 15 近似 / 3 负，中位增幅 7.62 pp），按 0.40 权重贡献总增量的**约 87%**；Creation 仅 +1.39 pp，Create-and-Edit 仅 +3.17 pp。
- **Agent 框架比较（固定 Opus 5.5，Table 5）**：Claude Code 50.87% vs mini-swe-agent 42.79%（Create +8.07 pp），但 Create-and-Edit 反而 mini-swe-agent 略高（41.38% vs 39.69%），整体差 +3.08 pp 的 95% CI `[-1.15, 7.31]` 未建立统计优势。
- **多模态分化最剧烈**：13 个系统在 Image-to-CAD 上跨度 **76.49 pp**（8.18%–84.66%）；Gemini 3.8 Flash 在同一模型下换用 mini-swe-agent 多模态桥接比 Antigravity 高 **13.65 pp**（31.10% vs 17.45%）。
- **零分构成（1,300 次试验，Table 6）**：共 **393 次零分（30.23%）**——Creation 22.56%、Create-and-Edit **41.54%**、Image-to-CAD 27.50%。5 道题全部 13 系统零分（全在 Create-and-Edit）；326 次涉及几何零分，33 次仅规范零分，23 次异常。

## 与其他工作对比

| 基准 | 目标对象 | 评分方式 | 与 Parametric CAD Bench v3 的关系 |
|------|----------|----------|-----------------------------------|
| **Parametric CAD Bench v3**（本页） | 原生 FreeCAD 单实体（100 题） | 确定性几何 + 规范调和平均 | 离线可复现、聚焦参数化单零件与工程图重建 |
| [CADFlow](./paper-cadflow.md) | 5 领域 130 题（FreeCAD + KiCad） | 程序化硬检查 + 独立裁判智能体 | 互补：CADFlow 覆盖装配、跨领域与 PCB，但依赖前沿 LLM 裁判 |
| MIT CADBench | CadQuery 程序（18K 样本） | 几何 IoU / Chamfer 等 | 测大规模重建与模态迁移，无原生应用特征树与交互工具流 |
| BenchCAD 1.0/2.0 | CadQuery 工业件 / 装配 | 几何相似度与工具调用 | 接口为代码库而非 FreeCAD 原生文档与参数树 |
| [Pointer-CAD v2](./paper-pointer-cad-v2.md) | 学习式命令序列 | Vertex/Edge/Face 精度 + RMR@3 | 研究专有模型架构消除量化误差；本基准评通用智能体系统 |
| [PDF 图纸 PMI 提取对比](../comparisons/pdf-engineering-drawing-pmi-ocr-vlm.md) | 2D 图纸字段提取 | F1 / 幻觉率 / 字符改写率 | 下游不同：PMI 抽出结构化公差表，本基准直接重建 3D 参数化零件 |

## 结论

**一句话总判：2026 年底「看二维工程图重建单零件」进步最快（贡献 Opus 5→5.5 约 87% 的总分增量），但两阶段「建后再改」（41.54% 零分率）仍是明显短板，且必须把模型分数连同 API 成本、耗时与验证器局限一起读。**

1. **看图重建是最大区分器** — 13 系统在 Image-to-CAD 上拉开 76.49 pp，且图像传输桥接（如 mini-swe-agent base64 图片通道）本身就能改变 13.65 pp。
2. **「改型题」仍未真正检验设计意图** — Create-and-Edit 不仅零分率最高（41.54%），而且只评双文件不查特征历史继承，产线验收必须另加特征树复用检查。
3. **关注成本–得分–速度帕累托** — Codex + GPT-6 Astra 以 $5.59/分、14.42 min 拿下最佳性价比；Opus 5.5 领先 4.17 分需付出 1.81× 成本与 2.25× 时长。
4. **失效预算防止大规格稀释错误** — 桁架板 `freecad-2002df3ce7` 有 86 个参数，失败 ≥ 10 个即归零，8/13 系统仅因规范轴归零——比全局形状相似度更能拦截关键尺寸失误。
5. **测的是完整系统而非裸模型** — Agent 工具、提示词、图像通道、容器环境与 OCCT 内核构建版本都会影响结果。
6. **开源验证器可独立复用** — `gnucleus-freecad-validator`（Apache-2.0）无需 LLM 即可落地到零件回归测试，但要留意圆环体 OBB 上游缺陷与安全隔离边界。

## 局限与风险

- **单实体局限**：不覆盖多件装配配合、干涉运动学、自由曲面、GD&T/公差链或制造签核。
- **面分解敏感性**：不同特征树生成几何等价实体时，面心分布差异仍可能压低 ICP 分数。
- **单次采样与污染风险**：主榜单每题仅 1 次正式尝试，且公开资源与闭源模型训练数据不可见，存在潜在数据污染与系统混淆。
- **安全边界**：`param_check.py` 执行任意 Python，对不可信 `.FCStd` 须在无网、最小挂载的隔离容器内评分。

## 关联页面

- [文字生成 CAD（Text-to-CAD）](../concepts/text-to-cad.md) — 上游建模范式与工程路线
- [CADFlow](./paper-cadflow.md) — 同期的多领域原生工作流基准（互补对照）
- [PDF 图纸 PMI 提取：OCR 与 VLM 可靠性比较](../comparisons/pdf-engineering-drawing-pmi-ocr-vlm.md) — 二维工程图理解与下游差异
- [FreeCAD](./freecad.md) · [FreeCAD MCP](./freecad-mcp.md) — 宿主平台与交互工具层
- [Pointer-CAD v2](./paper-pointer-cad-v2.md) — 消除量化误差的专用命令序列方法
- [参数化 CAD 建模流程](../methods/parametric-cad-workflow.md) · [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md) — 建模规范与评测方法论
- [机器人建模与数字孪生纵深路线](../../roadmap/depth-robot-modeling-digital-twin.md) — Stage 1 CAD 准备与 AI 草稿校验

## 参考来源

- [Parametric CAD Bench v3 论文全文归档（arXiv:2611.02659v1）](../../sources/papers/parametric_cad_bench_v3_arxiv_2611_02659.md)
- [gNucleus-AI/freecad-validator 仓库归档](../../sources/repos/freecad-validator.md)
- [cadbench.ai 项目页归档](../../sources/sites/cadbench-ai.md)
- [泊松比《2026 全球 AI-CAD 年终盘点！》（二手线索归档）](../../sources/blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md)

## 推荐继续阅读

- [arXiv:2611.02659 论文原文（HTML）](https://arxiv.org/html/2611.02659)
- [Parametric CAD Bench 官网与榜单（cadbench.ai）](https://cadbench.ai/)
- [Harbor v3 数据集与运行轨迹](https://hub.harborframework.com/datasets/gnucleus-ai/cad-bench/v3)
- [gnucleus-freecad-validator 官方仓库（Apache-2.0）](https://github.com/gNucleus-AI/freecad-validator)

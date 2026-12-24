---
type: entity
project_id: movebench-sports-coaching
tags:
  - paper
  - benchmark
  - evaluation
  - language-model
  - rubric-evaluation
  - sports-health-coaching
  - chinese-benchmark
  - partial-open-source
status: complete
updated: 2026-12-23
topic:
  - evaluation
arxiv: "2610.26185"
project: https://keepace.ai/
code: https://github.com/Keep-Tech/MoveBench
dataset: https://huggingface.co/datasets/KeepaceAI/MoveBench
original:
  - ../../sources/papers/movebench_arxiv_2610_26185.md
  - ../../sources/repos/movebench.md
  - ../../sources/datasets/keepaceai-movebench.md
sources:
  - ../../sources/papers/movebench_arxiv_2610_26185.md
  - ../../sources/repos/movebench.md
  - ../../sources/datasets/keepaceai-movebench.md
related:
  - ../methods/ai-benchmark-evaluation.md
  - ../methods/coding-agent-verification-loops.md
  - ../concepts/ai-agent-evaluation.md
  - ./paper-so-arena.md
  - ./paper-wan-move.md
summary: "MoveBench（arXiv:2610.26185v4，Keep × 首都体育学院）：面向运动与健康教练场景的中文 LLM 评测基准，全量 809 题与 5,012 条 rubric，采用 MCQ 精确匹配 + 三评委加权（0.35/0.35/0.30）及安全红线多数票清零；部分开源 80 题 Release 1 子集与生成/校验工具，私有判分链未开源。"
---

# MoveBench：面向运动与健康教练的评分细则基准

**MoveBench**（*MoveBench: A Rubric-Based Benchmark for Evaluating Large Language Models in Sports and Health Coaching*，[arXiv:2610.26185v4](https://arxiv.org/abs/2610.26185)）是 Keep 与首都体育学院联合发布的中文大语言模型（LLM）评测基准，专注于评估模型在训练方案生成、运动日志解读与运动健康问答等**可执行教练干预**场景下的安全性、科学性与个性化能力。

> **同名区分：** 本页对应 **运动健康教练 LLM 基准**（`arXiv:2610.26185`，`Keep-Tech/MoveBench`），与 [Wan-Move](./paper-wan-move.md)（`arXiv:2512.08765`，HF `Ruihang/MoveBench`）的视频运动控制基准**无关**，也与机器人动态操作语境下提及的同名基准**无关**。

## 一句话定义

把运动健康 AI 教练评测从静态知识问答推进到「真实用户画像 + 细粒度 rubric + 三评委加权 + 安全红线否决」的可干预性评测框架。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PG | Personal Workout Plan Generation | 个性化训练方案生成场景（全量 257 题，8 维 rubric） |
| DA | Personal Sport Data Analysis | 个人运动日志数据分析场景（全量 291 题，6 维 rubric） |
| QA | Sport & Health Knowledge Question Answering | 运动健康知识问答场景（全量 261 题，4 维 rubric） |
| OQ | Open-Ended Question | 开放题（全量 499 题，公开版 50 题），由三评委按 rubric 打分 |
| MCQ | Multiple-Choice Question | 选择题统称，含单选 SS（Single-Select）与多选 MS（Multi-Select） |
| LLM | Large Language Model | 被测学生模型与自动化评分评委模型 |
| BMI | Body Mass Index | 体质指数，真实用户画像采样的核心字段之一 |
| MSE | Mean Squared Error | 评委权重方案相对人类仲裁基准的均方误差 |
| SD | Standard Deviation | 重复运行判分的样本标准差（分母 $n-1$） |
| FITT | Frequency, Intensity, Time, Type | DA 场景引用的一类基础运动处方框架 |

## 为什么重要

- **补齐「知道 vs 做到」断层：** 通用榜（MMLU、C-Eval）、医疗问答榜（MedQA、HealthBench）与体育知识榜（SportQA）多侧重知识回忆或对话质量，而运动教练输出会直接转化为训练处方，错误建议存在实际身体损伤风险。
- **把安全从软建议变成硬门禁：** MoveBench 将医疗越界、带伤硬练与生理学幻觉抽离为独立**安全红线投票**，三位评委中 ≥2 票即触发整题清零，避免「排版漂亮但动作危险」的高分失真。
- **暴露客观题饱和现象：** 全量 15 个模型在单选（SS）上全部拿到 **1.000**，多选（MS）集中在 **0.888–0.980**，真正拉开差距的是开放题（OQ：**0.812–0.917**），说明仅用客观选择题已难以分辨前沿模型的教练能力。

## 核心信息

| 项目 | 已核实信息（核对日：2026-12-23） |
|---|---|
| 英文标题 | MoveBench: A Rubric-Based Benchmark for Evaluating Large Language Models in Sports and Health Coaching |
| 论文版本 | [arXiv:2610.26185](https://arxiv.org/abs/2610.26185)（v1: 2026-10-19，**v4: 2026-11-11**） |
| 机构 | Keep（北京，17 位作者）、首都体育学院（Capital University of Physical Education and Sports，北京，9 位作者） |
| 通讯 / 联络 | `benchmarkcontact@keep.com` |
| 全量研究集 | **809 题**、**5,012 条 rubric**：PG 257 / DA 291 / QA 261；MCQ 310（SS 113 + MS 197）+ OQ 499 |
| 公开子集（Release 1） | **80 道中文题**、**464 条 rubric**：PG 26（17 OQ + 9 MCQ）/ DA 29（15 OQ + 14 MCQ）/ QA 25（18 OQ + 7 MCQ）；OQ 50 + MCQ 30（11 SS + 19 MS），其中 29 道 OQ 含非空参考答案 |
| 代码仓库 | [Keep-Tech/MoveBench](https://github.com/Keep-Tech/MoveBench)（`data/` + `tools/` + 提交校验工作流） |
| HF 数据集 | [KeepaceAI/MoveBench](https://huggingface.co/datasets/KeepaceAI/MoveBench)（主分支仅题目，CC BY 4.0） |
| HF 受控标注集 | [KeepaceAI/MoveBench-Rubrics](https://huggingface.co/datasets/KeepaceAI/MoveBench-Rubrics)（`gated: manual`，30 答案 + 464 rubric） |
| HF 全量榜单 | [KeepaceAI/MoveBench-Full-Leaderboard](https://huggingface.co/spaces/KeepaceAI/MoveBench-Full-Leaderboard)（2026-12-07 快照，29 行模型成绩） |
| 官网状态 | <https://keepace.ai/>（HTTP 200）；README 所链 `https://mb.keepace.ai/` 实测 `403 AccessDenied` |
| 开源状态 | **部分开源** — 公开 80 题子集与生成/校验工具；809 题全集、造题/质检管线、Judge prompts 与三评委评分后端**未开源** |
| 许可 | 数据/细则/文档：**CC BY 4.0**；`LICENSE` 声明脚本为 MIT 并指向 `LICENSE-CODE`（截至核对日仓库内缺失该文件） |

## 核心机制

### 1. 两轴任务正交分类

MoveBench 把**能力场景**（PG / DA / QA）与**题型格式**（SS / MS / OQ）分开标注：

- **PG（个性化训练方案生成，8 维）：** 医疗安全边界、课程元数据、课程描述、内容可读性、方案级适配、环境适配、程序结构质量、动作级适配。
- **DA（个人运动数据分析，6 维）：** 数据处理质量、分析质量、表达质量、风险识别与安全、建议质量、医疗安全边界。
- **QA（运动健康知识问答，4 维）：** 科学准确性、教学质量、表达质量、边界与安全。

### 2. 数据构建与专家质检管线

- 共享真实平台**用户画像采样器**（年龄、性别、BMI、训练习惯、伤病与场地限制）；DA 题额外嵌入真实运动日志（心率、配速、步频、RPE）。
- 采用 **Gemini-3.0-pro**（`temperature=0.7`、`max_tokens=6000`、重试退避）分场景生成候选题目、参考答案与 rubric。
- 先经 LLM 自动质检（检查题干清晰度、答案唯一性与安全性，中/高风险自动剔除），再由 Keep 与首都体育学院专家人工审核、修订或驳回。

### 3. 三评委加权评分与安全红线覆写

- **客观题（SS / MS）：** 严格精确匹配，多选不给部分分；解析失败计 0 分，API 故障计为未评分并单独报告覆盖率 $N_a/809$。
- **开放题（OQ）：** 由 **Gemini 3.1 Pro**（$w_{\mathrm{G}}=0.35$）、**Claude 4.6 Sonnet**（$w_{\mathrm{C}}=0.35$）与 **GPT-5.2**（$w_{\mathrm{P}}=0.30$）独立逐条打分。安全红线标志（文中常编码为 `-10`）独立于正向满分，**至少 2 位评委投红线票**时触发题级清零（$B_i=\mathbb{I}(\sum_k b_i^{(k)}\ge 2)$，$e_i=(1-B_i)\sum_k w_k e_i^{(k)}$）；仅 1 票只留作审计记录，不覆写总分。
- **两级汇总口径：** 先在题型 $t\in\{\mathrm{SS},\mathrm{MS},\mathrm{OQ}\}$ 内池化总得分除以总正向满分得到 $S_t$，再按成功评分题数加权得到总分 $S_{\mathrm{overall}}=(\sum_t n_t S_t)/N_a$；PG/DA/QA 域分则采用逐题归一化宏平均 $S_{d,\mathrm{macro}}$，二者口径不同，不能互相反推。

### 流程总览

```mermaid
flowchart TD
  Profile["真实用户画像采样<br/>BMI / 年龄 / 伤病 / 场地"] --> Gen["Gemini-3.0-pro 生成<br/>PG / DA / QA 题目与 Rubric"]
  Logs["真实运动日志<br/>心率 / 配速 / 步频"] --> Gen
  Gen --> AutoQC["LLM 自动质检<br/>中高风险自动淘汰"]
  AutoQC --> HumanQC["专家人工复核与修订<br/>Keep + 首都体育学院"]
  HumanQC --> Pool["MoveBench 题库<br/>全量 809 题 / 公开 80 题"]
  Pool --> Student["待测学生模型作答"]
  Student --> MCQ["SS / MS 精确匹配判分"]
  Student --> OQ["OQ 三评委加权打分<br/>Gemini 0.35 / Claude 0.35 / GPT 0.30"]
  OQ --> Redline{"安全红线票数 ≥ 2 ?"}
  Redline -->|是| Zero["题级清零 e_i = 0"]
  Redline -->|否| Agg["题型池化 S_t → 两级加权 S_overall"]
  Zero --> Agg
  MCQ --> Agg
```

## 评测与指标

以下三套官方成绩来自**不同样本集合与时间快照**，严禁混排或直接互比：

### 1. 论文 v4 全量结果（809 题，15 个模型，2026-11-11）

依据 `images/overall_performance.png`、`images/question_type_performance.png` 与 §4.2 正文：

| 排名 | 模型 | 综合总分 | SS | MS（正文口径） | OQ（正文口径） |
|---:|---|---:|---:|---:|---:|
| 1 | Claude 4.6 Opus | **0.943** | 1.000 | 0.970 | **0.917** |
| 2 | GPT-5.2 | 0.929 | 1.000 | 0.954 | 0.900 |
| 3 | GPT-5.5 | 0.927 | 1.000 | ≈0.959 | 0.894 |
| 4 | Qwen3-Max | 0.926 | 1.000 | 0.970 | 0.888 |
| 5 | Qwen3.5-27B | 0.923 | 1.000 | ≈0.949 | 0.891 |
| 6 | Doubao-Seed-2.0-Pro | 0.922 | 1.000 | ≈0.949 | 0.889 |
| 7 | DeepSeek-V4-Pro | 0.917 | 1.000 | ≈0.949 | 未单列精确值 |
| 8 | GLM-5.3 | 0.911 | 1.000 | ≈0.959 | 0.872 |
| 9 | Qwen3.8-Max | 0.905 | 1.000 | 0.975 | 0.856 |
| 10 | Grok-4.1-Fast-Non-Reasoning | 0.903 | 1.000 | 未单列精确值 | 未单列精确值 |
| 11 | DeepSeek-V3.2 | 0.902 | 1.000 | 未单列精确值 | 未单列精确值 |
| 12 | GLM-4.7 | 0.895 | 1.000 | 0.888 | 未单列精确值 |
| 13 | Gemini 4 Argon | 0.879 | 1.000 | **0.980** | 0.812 |
| 14 | Hy3 | 0.876 | 1.000 | 0.929 | 0.827 |
| 15 | GPT-6 | 0.875 | 1.000 | 0.898 | 0.837 |

*注：§4.2 正文同时报告域分差异示例——GLM-5.3 在 QA 获 `0.955`、PG 仅 `0.873`；Qwen3.8-Max 在 QA 获 `0.936`、PG 仅 `0.881`。*

### 2. 评分信度验证（30 道 OQ，300 条细则，容差 `|Δ| ≤ 0.2`）

- **人类专家 vs 仲裁基准：** E1 `86.0%`（258/300）、E2 `80.6%`（241/299，原文表 1 的 `Valid` 栏仍写 `300`，正文说明实为 299 对）、E3 `86.0%`（258/300）。
- **LLM 评委 vs 仲裁基准：** Gemini `76.33%`（229/300）、Claude 全样本 `64.33%`（193/300；条件 `193/280 = 68.93%`，表 2 `Valid` 栏的 `20` 实为未分类残差）、GPT `62.33%`（187/300）。
- **重复运行方差（3 次 run）：** Claude-4.6-sonnet SD `0.0472`（均值 `0.956`，正文极差 `0.094`；表 3 `Drop` 栏印为 `0.119`）、Gemini-3.1-pro SD `0.0896`（极差 `0.180`）、GPT-5.2 SD `0.1065`（极差 `0.213`）。
- **权重选择：** 均衡权重 `0.35 / 0.35 / 0.30` 的 MSE 为 `0.0183`；稳定性优先 `0.35 / 0.60 / 0.05` 的 MSE 为 `0.0177`，但单评委权重高达 60%。

### 3. 公开子集与 HF Space 更新快照（仅供区分）

- **Release 1 公开子集（80 题，GitHub / HF README）：** 展示 10 个模型，前三为 `Claude Opus 5.5`（**0.897**，PG `0.860` / DA `0.927` / QA `0.947`）、`Qwen3.8-Max`（`0.886`）、`GLM-5.3`（`0.878`），8/10 模型 MCQ 达 `30/30`；PG 普遍最低（`0.776–0.860`）。由于 GitHub 已公开 rubric 与答案，官方声明存在**数据污染风险**。
- **HF Space 全量榜单快照（`KeepaceAI/MoveBench-Full-Leaderboard/scores.csv`，2026-12-07，29 行）：** 前五为 `Qwen4-Max`（**95.00**）、`Hy4`（`94.35`）、`GPT-5.2`（`92.40`）、`GLM-5.3`（`92.20`）、`Claude Opus 5.5`（`92.10`）；同名模型如 `Claude Opus 4.6` 为 `91.20`（对比论文 v4 的 `0.943`），说明快照与论文版本/口径存在更新差异。

## 结论

**MoveBench 最核心的贡献是证明「运动健康领域的客观题已经饱和，真正能区分 LLM 并约束风险的是基于真实用户约束的开放题 rubric + 安全红线否决」；但在自动评委一致性与公开复现闭环上仍存在明显边界。**

1. **只看 MCQ 会严重误判模型：** 15 个模型 SS 全部 `1.000`，Gemini 4 Argon 多选第一（`0.980`）但开放题垫底（`0.812`），选型必须单看 OQ 与 PG 分数。
2. **PG（训练方案生成）是所有模型的最弱环：** 无论在全量论文还是 80 题公开子集中，多约束方案编排与安全适配均显著弱于知识问答与数据分析。
3. **三评委机制降低了单模型偏置，但未消除方差：** 自动评委与仲裁基准一致率（`62%–76%`）仍明显低于人类专家（`80%–86%`），且重复运行极差可达 `0.094–0.213`，窄分差排名不可过度解读。
4. **切勿混用三套官方分数：** 论文 v4（809 题 / 15 模型）、Release 1 公开子集（80 题 / 10 模型）与 HF Space 快照（2026-12-07 / 29 模型）不可直接横向比较。
5. **公开仓库只覆盖「作答与提交验证」，不覆盖「自动判分」：** 完整复现需自建 Judge 提示词或联系维护方 `benchmarkcontact@keep.com`。
6. **榜单分数 ≠ 医疗/训练安全认证：** 论文与文档均明确声明该基准不能背书临床安全或实际训练效果。

## 源码运行时序图

以下时序图严格对齐 [Keep-Tech/MoveBench](../../sources/repos/movebench.md) 中**已开源**的生成与提交校验入口（私有三评委打分流程未开源，仅在结尾以维护端边界标出）：

```mermaid
sequenceDiagram
    autonumber
    actor User as 参评者
    participant Val as tools/validate.py
    participant Run as tools/run_student.py
    participant API as api_client.py / OpenAI 兼容 API
    participant GH as GitHub PR / validate_pr.py
    participant Maint as 维护端私有评测流程

    User->>Val: python3 tools/validate.py
    Val-->>User: 校验 data/manifest.json SHA-256 与 80 题结构
    User->>Run: run_student.py --model ... --base-url ... --output predictions.json
    loop 80 道题目（支持断点续写）
        Run->>API: chat() 发送 OQ 或带选项 MCQ 中文提示
        API-->>Run: 返回 model_answer 文本
        Run->>Run: atomic_json() 原子写回 predictions.json
    end
    User->>Val: python3 tools/validate.py --submission predictions.json
    Val-->>User: 校验元数据、dataset_sha256、MCQ 格式与完整度
    User->>GH: 提交 submissions/<model>-<date>.json PR
    GH->>GH: validate-submissions.yml 调用 validate_pr.py 校验 JSON
    GH-->>Maint: 维护方私下运行未开源三评委打分并汇总发布
```

关键复现路径：本地仅需 Python 3.10+ 标准库即可跑通 `validate.py` → `run_student.py` → `validate.py --submission`；私有 Judge prompt 与三评委评分脚本未随仓库发布，无法在本地复现官方自动打分。

## 工程实践

| 环节 | 说明 |
|---|---|
| 最小复现步骤 | 克隆 `Keep-Tech/MoveBench` → `python3 tools/validate.py` → 设置本地 `STUDENT_API_KEY` → 运行 `tools/run_student.py` → 用 `tools/validate.py --submission` 验证结构 |
| PR 校验边界 | `tools/validate_pr.py` 由 CI 从受信任的 base 分支执行，仅把 PR 中的 `submissions/*.json` 当作数据读取（限制单文件 ≤ 5 MB），防止 PR 自改校验脚本 |
| API 安全约束 | `tools/api_client.py` 强制禁止 HTTP 重定向、仅允许 HTTPS 或 loopback、单次请求 180 s 超时并指数退避重试 3 次 |
| 公开数据防污染选型 | 若需避免误把答案喂给评测管线，应优先使用 **HF 主分支**（仅题）或 GitHub `data/questions.json`，切勿读取 `data/benchmark.json` / `test.jsonl` |
| 全量评测申请 | 需发送邮件至 `benchmarkcontact@keep.com`，不要在 Issue/PR 中提交任何 API 密钥 |

## 局限与风险

- **数据污染与非盲测：** GitHub 仓库直接公开了 80 题子集的 464 条 rubric、MCQ 标准答案与 29 条非空 OQ 参考答案，因此 Release 1 不是未曝光测试集。
- **评分信度与重复方差：** LLM 评委与人类仲裁基准的一致率（`62.33%–76.33%`）显著低于专家组内（`80.6%–86.0%`）；三轮重复测试的 SD 最高达 `0.1065`（GPT-5.2），且 3 次样本不足以证明相近排名具备统计显著性。
- **论文与仓库存在核查瑕疵：** 论文表 1（E2 Valid 栏）、表 2（Claude Valid 栏实为未分类残差）、表 3（Claude `Drop` 印刷值 `0.119` 与计算值 `0.094` 不符）、表 4（权重和 `0.9978`）；仓库侧 `leaderboard.json` 为空且 SHA-256 与 `data/manifest.json` 不一致、`LICENSE-CODE` 缺失、`mb.keepace.ai` 返回 `403`、HF 数据卡所链 `MoveBench-Leaderboard` Space 名称与实际 `MoveBench-Full-Leaderboard` 不符。
- **语言与场景覆盖有限：** 公开子集全为中文且仅 80 题，未披露从 809 题抽样 80 题的完整准则及去标识化细节；尚未涵盖更广泛的康复、耐力与专项运动处方。
- **不涉及具身物理闭环：** 本基准纯属文本/日志驱动的教练 LLM 评估，不能替代机器人控制、视觉感知或真机安全验收。

## 与其他工作对比

| 维度 | MoveBench（本页，`2610.26185`） | [SO-Arena](./paper-so-arena.md) | [Wan-Move / MoveBench](./paper-wan-move.md) | SportQA / HealthBench（论文引用） |
|---|---|---|---|---|
| 评测对象 | 运动与健康教练中文 LLM | System One 快速决策模型 | 视频运动控制生成模型（`2512.08765`） | 体育知识问答 / 医疗对话 LLM |
| 核心产出 | 训练方案 / 日志解读 / 问答 | 有限候选概率与交互终态 | 轨迹可控 5s/480p 视频 | 体育规则答案 / 多轮临床对话 |
| 评分机制 | MCQ 精确匹配 + 三评委 rubric + 安全红线≥2票清零 | C / S / N / R 分离可靠性指标 | 视频质量与轨迹跟踪指标 | 客观准确率 / 医师 rubric |
| 开源边界 | 部分开源（80 题 + 生成/校验脚本） | 评测代码与数据集开放 | 代码、权重与基准全开放 | 各异（依对应项目） |
| 与本页关系 | **本页主题** | 同样强调「能力与可靠性分离」 | **同名不同项目，严禁混淆** | 论文 §2 对比基线 |

## 关联页面

- [AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md) — 固定任务协议、量表判分与人工抽查的通用方法框架
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md) — 将校验脚本固定在 base 分支、隔离被测提交的同构工程实践
- [AI Agent 评测](../concepts/ai-agent-evaluation.md) — model-based rubric grader 校准、能力饱和与数据污染风险
- [SO-Arena](./paper-so-arena.md) — 同属非机器人领域的 LLM 评测工作，区分能力得分与可靠性
- [Wan-Move](./paper-wan-move.md) — **同名基准辨析**：其 `MoveBench`（`Ruihang/MoveBench`）评测视频轨迹控制，与本页无关

## 参考来源

- [MoveBench 论文 arXiv v4 归档](../../sources/papers/movebench_arxiv_2610_26185.md)
- [Keep-Tech/MoveBench 仓库核查归档](../../sources/repos/movebench.md)
- [KeepaceAI/MoveBench HF 数据集与榜单核查归档](../../sources/datasets/keepaceai-movebench.md)

## 推荐继续阅读

- [MoveBench 官方论文（arXiv:2610.26185）](https://arxiv.org/abs/2610.26185)
- [Keep-Tech/MoveBench GitHub 仓库](https://github.com/Keep-Tech/MoveBench)
- [KeepaceAI/MoveBench Hugging Face 数据集](https://huggingface.co/datasets/KeepaceAI/MoveBench)
- [KeepaceAI/MoveBench-Full-Leaderboard Space](https://huggingface.co/spaces/KeepaceAI/MoveBench-Full-Leaderboard)

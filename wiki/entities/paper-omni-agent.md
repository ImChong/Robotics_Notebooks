---
type: entity
project_id: omni-agent
arxiv: "2612.35524"
project: "https://omni-verses.github.io/Omni-Agent/"
code: "https://github.com/Omni-Verses/Omni-Agent"
repository_owner: Omni-Verses
dataset: "https://huggingface.co/datasets/Omni-Verses/OmniSense-Bench"
docs: "https://github.com/Omni-Verses/Omni-Agent/blob/main/docs/guide.md"
tags: [paper, agentic, multimodal, benchmark, oxford, nus]
status: complete
updated: 2026-12-30
summary: "Omni-Agent 通过文件结构核验、信号测量工具与独立轨迹复核，让现成 LLM 在不重新训练的情况下处理非原生模态。"
original:
  - ../../sources/papers/omni-agent-arxiv-2612-35524.md
sources:
  - ../../sources/papers/omni-agent-arxiv-2612-35524.md
  - ../../sources/repos/omni-agent.md
  - ../../sources/sites/omni-agent.md
  - ../../sources/datasets/omnisense-bench.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
---

# Omni-Agent：面向任意模态的可核验智能体执行框架

## 一句话定义

把传感器及多媒体文件的解码、测量和证据复核外置为可调用工具，让已有语言模型基于实际测量结果推理，而不必为每类信号重新训练输入编码器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 大语言模型 |
| MCP | Model Context Protocol | 外部工具接入协议 |
| AST | Audio Spectrogram Transformer | 声音事件识别专家 |
| OCR | Optical Character Recognition | 图像文字识别 |
| ECG | Electrocardiogram | 心电信号 |
| PPG | Photoplethysmography | 光电容积脉搏波 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 原文 | Omni-Agent: Harnessing Agents for Any Modality；arXiv:2612.35524v1，2026-12-21 |
| 作者 | Hao Fei、Mingyang Hao、Tianjie Ju、Bobo Li、Shengqiong Wu |
| 机构 | 牛津大学（University of Oxford）、新加坡国立大学（National University of Singapore） |
| 开放状态 | MIT 代码、PyPI 0.3.0、公开评测任务及非商业研究输入归档；使用外部 LLM 与可选专家 |
| 基准 | OmniSense-Bench，238 任务，999 评分项 |

## 为什么重要

传感器数据并非仅图像和文字。对于机器人日志，采样率、时间戳、坐标系、单位、通道排列或字节序错误会产生看似合理但不可信的数字。该工作将模态、数据形态、文件编码分离，先确认测量对象再解释数据，适合作为机器人离线排障和实验复核工具的设计参考。

## 核心原理

- **结构抽象**：126 个模态图谱条目（9 个家族，7 个描述维度）由测量量、对象、获取原理刻画；映射到 11 种数据形态（10 基础、1 组合）。图谱仅 15 种标记为常用原生多媒体输入；并非 126 个原生神经编码器。
- **Sense**：先生成格式卡片，核查单位、布局、时间基准、方向及参考坐标系。对未声明的候选字节布局按时序粗糙度（归一化相邻差）排序，若赢家不够明确则保留未决；无符号回绕比例超过 0.1% 时惩罚分数 ×10，候选排序比率门槛 2.5。不能把启发式误认为校准真值。
- **有界测量**：信号保存在句柄背后，不把全序列塞入上下文。300 桶最小/最大值概览保留尖峰；模型再查询时间段、原始信号或频谱。图像、音频、视频及体数据由粗到细缩放或抽取；可选 AST、ECAPA-TDNN、Tesseract、YOLOv8/ByteTrack 专家提供事实线索。
- **Mind**：主任务与两条独立新轨迹并行解题，辅助模型比较结论，只有出现实质分歧才由新裁决轨迹重测文件；结果以继续提示交回主轨迹，而不是直接多数票。数值默认比较容差 2% 或题设精度。三条轨迹共享误差来源仍可能一致出错。

## 流程总览

```mermaid
flowchart TD
    F["原始文件与问题"] --> C["格式卡片与候选解码核验"]
    C --> S["信号句柄与粗粒度概览"]
    S --> L["主模型选择测量工具"]
    L --> M["局部精细测量与专家证据"]
    M --> L
    L --> A["初始答案"]
    F --> R["两条独立解题轨迹"]
    A --> G{"实质分歧"}
    R --> G
    G -->|有| J["裁决轨迹重测原文件"]
    J --> V["主轨迹复核"]
    G -->|无| O["答案与审计记录"]
    V --> O
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant U as CLI / Agent.ask
    participant K as app.build / Kernel
    participant A as AgentLoop
    participant S as Sense plugins
    participant L as LLM backend
    participant M as CrosscheckPlugin
    U->>K: 加载 preset 与插件
    K->>A: LoopPlugin.run_turn
    A->>S: turn.start 生成卡片和概览
    A->>M: turn.start 捕获输入并启动副轨迹
    loop 工具调用循环
        A->>L: request.before 窗口管理后请求
        L-->>A: 工具调用
        A->>S: tool.before 检查并执行测量
        S-->>A: 有界结果或文件句柄
    end
    A->>M: 答案门控
    opt 检出分歧
        M->>M: 比较并启动独立裁决轨迹
        M-->>A: continue_with 复核提示
        A->>L: 复核后给出最终答案
    end
    A-->>U: result.json 与 events.jsonl
```

固定源码中 `omni_agent/app.py` 构建 Kernel，`base/loop.py` 驱动模型与工具，`sense/engine.py` 提供信号句柄，`mind/crosscheck.py` 负责分歧门控。默认 `omni` 继承 `sense`，后者继承 `tools`；MCP 的 Sense 工具可单独使用，而完整 Mind 通过 `omni_ask` 调用。

## 评测与消融

OmniSense-Bench 的 88 个开发任务、150 个测试任务合计 238 个，17 类、106 种扩展名、1,187 个输入文件；实际覆盖 86 个模态条目，其中测试覆盖 71 个。评分分离 S1 结构、S2 数值、S3 内容、S4 跨模态对齐与 M1–M3 推理、M4 信息不足。答案先由 GPT-5.5 抽取，再由 Python 比对真值；按任务平均，而非把所有评分项混加。测试 657 项中 361 项 S、223 项 M1–3、73 项 M4。主文运行中文题，英文翻译未报告同等效果。

| 底座/比较 | 硬感知准确率 | 总体回答准确率 | 硬回答准确率 |
|---|---:|---:|---:|
| GPT-5.5 tools | 76.4% | 85.6% | 66.7% |
| GPT-5.5 + Sense | 85.1% | 89.4% | 85.4% |
| GPT-5.5 + Sense/Mind | 88.5% | 90.6% | 87.5% |
| GPT-6.2-sol tools | 94.8% | 93.5% | 87.5% |
| GPT-6.2-sol + Sense/Mind | 96.9% | 95.4% | 94.8% |
| GPT-5.4-mini tools → 完整 | 45.1% → 67.7% | 29.4% → 64.6% | 15.6% → 58.3% |

## 与仅工具基线及其他 Harness 对比

以上为作者报告。十个底座平均困难感知 +10.1 个百分点、困难回答 +15.0、总体回答 +8.8、总体感知 +6.1。GPT-6.2-sol 总体感知在 tools 和完整框架均为 98.1%；DeepSeek Flash 的 Sense 总体回答 84.1%，完整反为 83.4%，说明多轨迹复核不是全指标单调提升。小型 GPT-5.4-mini 使用更强 GPT-5.5 作为比较及裁决模型，不能把所有收益归因于纯框架。

与 Claude Code + Claude Opus 5 比较，GPT-6.2-sol 完整硬感知 96.9% 对 84.4%，硬回答 94.8% 对 81.2%，全测试输入 token 中位数 147k 对 420k；模型底座不同，不是同底座效率消融。GPT-5.5 全任务 tools/Sense/Mind 输入中位数为 85k/94k/333k，困难任务 Sense 267k、Mind 1.23M；选择复核要看错误代价及成本。

## 结论

这是免后训练的通用文件感知与推理 Harness，工程价值是测量证据可查、错误时能重测，不能等同于原生机器人策略或实时多模态反馈控制。

- 先核对单位、时间戳及坐标系，再让 LLM 分析曲线。
- 先用 Sense 单轨迹做工具与解码回归；只有高代价或歧义任务才启用 Mind。
- 用已知真值、未声明布局、缺失通道与信息不足的合成样例分开验收感知和推理。
- 单独记录请求、证据、复核次数、实际 token 和延迟，不以模型自报完成作为验收。
- 物理机器人维持独立控制时钟、校准、超时及安全门控；本工作没有证明真机闭环操作性能。

## 工程实践

- 官方 [GitHub](https://github.com/Omni-Verses/Omni-Agent) 固定提交 af231250b073917ac1e1e6a3d8a660e0e103fd29，MIT；PyPI `omni-agent-harness` 0.3.0，Python ≥3.10，可用 CLI/Web/Python/MCP。源码有运行入口，不是只发布论文。
- `omni-agent open` 做本地卡片/概览无需模型调用；`omni-agent run` 与 `Agent.ask` 需指定外部模型，音频识别及部分专家需独立依赖。项目未提供独立的 Omni-Agent 基座权重。
- 本次独立核对 66 个 Python 文件 AST、238 个真值任务和 HF 清单；原仓库选定 kernel/types/app/bench/e2e 测试在合成 CSV/WAV/MP4 与 fake LLM 上 62 通过、2 跳过、1 取消选择。未下载完整输入归档、调用真实模型或重新评测论文。
- 机器人日志可先制作人工真值的离线数据集：同一时间事件由编码器/IMU/电流独立记录，验证对齐、单位和缺测拒答，然后再评估模型推理，避免把工具能打开文件当作传感器标定正确。

## 局限与风险

Mind 的比较接口失败时可能返回空分歧，主轨迹也可能不采纳裁决；一致不等于正确。默认主轨迹 40 步、副轨迹及裁决各 30 步，等待副轨迹可达 1800 秒；不存在硬实时承诺。外部 API 及可选程序涉及数据与费用边界；医疗、科学数据不可仅凭输出作决策。评分抽取仍受辅助模型误差影响；只测试给定任务分布。数据归档 CC BY-NC 4.0，合成输入及任务规格 CC BY 4.0，底层第三方数据、YOLO 等专家按其原许可；MIT 代码不代表全部内容可商用。

## 关联页面

- [Robot Agent Harness](../methods/robot-agent-harness.md)：工具契约、证据复核与执行边界。
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：分离感知与推理准确率、任务级评分与物理结果。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：离线日志测量可供感知与认知分项评估，物理操作成功率需要独立的闭环试验。

## 参考来源

- [论文全文核读](../../sources/papers/omni-agent-arxiv-2612-35524.md)
- [固定版本源码与测试](../../sources/repos/omni-agent.md)
- [官方项目页](../../sources/sites/omni-agent.md)
- [OmniSense-Bench 数据归档](../../sources/datasets/omnisense-bench.md)

## 推荐继续阅读

- [官方 Sense 文档](https://github.com/Omni-Verses/Omni-Agent/blob/main/docs/sense.md)
- [官方 Mind 文档](https://github.com/Omni-Verses/Omni-Agent/blob/main/docs/mind.md)
- [官方评测协议](https://github.com/Omni-Verses/Omni-Agent/blob/main/docs/bench.md)

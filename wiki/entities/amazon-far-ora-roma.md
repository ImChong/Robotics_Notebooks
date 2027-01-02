---
type: entity
project_id: amazon-far-ora-roma
project: https://ora-omni.github.io/
arxiv: "2612.49210"
code: https://github.com/amazon-far/Ora
repository_owner: amazon-far
tags: [paper, repo, robot-policy, bimanual-manipulation, action-token, long-context, berkeley, cmu, amazon]
institutions: [berkeley, cmu, amazon]
authors:
  - "Haoru Xue"
  - "Tonghe Zhang"
  - "Douglas Chen"
  - "Wenli Xiao"
  - "Chaoyi Pan"
  - "Ziqi Pang"
  - "Toru Lin"
  - "Sumedh Sontakke"
  - "Max Fu"
  - "Ken Goldberg"
  - "Pieter Abbeel"
  - "Rocky Duan"
  - "Peter Chen"
  - "Max Simchowitz"
  - "Shankar Sastry"
  - "Guanya Shi"
status: complete
updated: 2027-01-02
original:
  - ../../sources/papers/ora_arxiv_2612_49210.md
  - ../../sources/sites/amazon-far-ora.md
  - ../../sources/repos/amazon-far-ora-roma.md
  - ../../sources/repos/amazon-far-ora-flashrt-20261230.md
sources:
  - ../../sources/papers/ora_arxiv_2612_49210.md
  - ../../sources/sites/amazon-far-ora.md
  - ../../sources/repos/amazon-far-ora-roma.md
  - ../../sources/repos/amazon-far-ora-flashrt-20261230.md
  - ../../sources/blogs/haoru-xue-ora-architectural-convergence-20261222.md
related:
  - ../methods/robot-policy-learning.md
  - ../methods/ai-model-serving-inference.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-roma-vlm-policy.md
  - ./paper-robocolosseum.md
  - ./robocurve.md
  - ../methods/action-chunking.md
summary: "Ora 9B ROMA 在同一自回归 token 流中以 6 Hz 决定推理或 5 个 FSQ 动作 token，驱动 30 Hz YAM 双臂；ABC 仿真 421/580 成功，Ember-0 真机严格整任务成功率 10.8%。"
---

# Amazon FAR Ora：实时长上下文机器人动作模型 | Real-Time, Long-Context Robot Intelligence

[论文 v1](https://arxiv.org/abs/2612.49210v1) · [全文 PDF](https://arxiv.org/pdf/2612.49210v1) · [项目](https://ora-omni.github.io/) · [代码](https://github.com/amazon-far/Ora) · [权重](https://huggingface.co/collections/Amazon-FAR/ora) · [Playground](https://huggingface.co/spaces/Amazon-FAR/Ora)

## 一句话定义

Ora 是 Amazon Frontier AI & Robotics 的 9B Realtime Omni Action Model（ROMA）。它在同一模型序列里交替做视觉语言推理和动作预测，不是南洋理工大学的 RoMA-27B，也不是以脚本工具调用为接口的 ORA 框架。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ROMA | Realtime Omni Action Model | 实时全模态动作模型 |
| LLM | Large Language Model | 统一 token 自回归语言模型底座 |
| FSQ | Finite Scalar Quantization | 用离散 token 表示连续动作块 |
| KV | Key–Value | 注意力键值缓存 |
| SLA | Service Level Agreement | 本文读作时限达标指标，不是控制安全保证 |

## 为什么重要

语言推理有用，但如果每一步都必须等模型把解释说完，双臂就会走走停停。Ora 让推理与动作共享上下文，并在部署端把下一块的生成与当前动作执行重叠。

## 核心机制

模型根据相机、机器人状态和语言指令持续更新上下文，交替产生推理文本与原生动作 token。部署端把生成的动作解码、排队并在本地控制时钟上执行。异步工位可在动作块起始处抓取下一次观测；仿真默认的 lockstep 允许物理时钟等模型，两种设置的时延不可直接比较。

```mermaid
flowchart LR
    A["相机、本体与用户指令"] --> B["长上下文自回归模型"]
    B --> C["推理文本与动作 token 交替输出"]
    C --> D["解码动作块并排队"]
    D --> E["双臂执行与观测采样"]
    E --> A
```

## 官方技术说明：模型每次读什么、输出什么

- 每个约 167 ms 的决策周期（约 6 Hz）读取三路相机、20 维本体观测与新指令。首个输出 token 决定开始文本推理、生成动作块或结束回合。
- 一个动作块用五个离散 token 表示，冻结的 12.6M 参数 FSQ 解码器联合还原五步双臂动作；每步共 20 个连续量（每臂相对平移 3、旋转表示 6、夹爪 1）。观测时刻为 t，动作块瞄准 30 Hz 时序的 t+5 至 t+9；块内各步都以 t 时刻实测末端位姿为锚点。**动作 token 不是逐关节角，也不是一个 token 对应一帧动作。**
- 例行观测及动作从全注意力 KV 缓存淘汰，指令、纠正和推理轮次及其触发观测则保留；Gated DeltaNet 的循环状态仍经过所有轮次。百万 token 指整个回合流，不表示百万 token 都同时保留在全注意力 KV 中。

## 正式论文：为什么动作 token 的误差分配比平均重建误差更重要

论文封面日期 2026-12-15，arXiv v1 实际提交 2026-12-30；16 位作者来自 UC Berkeley、CMU、Amazon FAR。此前网页技术说明已收录，这次补充 63 页论文正文与附录 A–F。

- Qwen3.5-9B 的 32 层为 8 组（每组 3 层 Gated DeltaNet + 1 层 full attention）。每轮当前图像、20 维状态（量化成文本）和用户输入进入同一流；4096 个动作 token 与文本共享 softmax，首 token 选择动作、思考或结束。不保留每个历史动作轮的完整 KV，但 GDN 状态保留压缩信息，训练 mask 与推理清理规则对齐。评测驻留上下文 131,072 token，百万 token 是回合累计流。
- 每块 5×20 连续量经 5 个 12-bit token（4 个 8 级标量，4096 种码）联合编码，60 bit/块；编码器与解码器各约 12.6M 参数，部署仅需解码器。块不重叠，观测 t 锚定世界系末端相对量，预测 [t+5, t+10)，不是逐关节 torque。论文动作边界重新锚定可以抑制累计坐标误差，但不能自动消除码本偏置或迟到块。
- 40M 真机示教动作块训练 codec，采用保持静止零点的量化范围、L1 损失与 µ-law（µ=30，夹爪不 compand），优先分配小位移精度。表 5 的静止臂偏差 1.58→0.12 mm、闭环 idle 漂移 4.65→1.04 mm/s（14 段仿真 round-trip，无策略参与），而对比同为 40M 数据的 MSE codec，大位移误差 9.5→13.7 mm、夹爪 MAE 0.025→0.047。扩大码本到 8192 反而使单 token 扰动 0.67→2.04 mm；不能只看平均重建误差。

## 训练配方

| 阶段 | 论文证据与条件 |
| --- | --- |
| 中训练 | 13.5k 小时机器人回合、808k 文档，机器人时长约 96% 真机遥操作、3% 仿真、1% 合成；整回合与 VLM 数据填到约 1.5M token；256 H200、100k 更新、约 0.6T token 容量。 |
| Agentic DAgger | 9 个 ABC 仿真任务收集 5,176 回合；教师 VLM 见特权状态、在动作错误或停滞时修改/补充文本并可回滚；Ora 自己生成恢复动作。6,667 条纠正有 2,068 条保留为用户干预、675 条改写既有推理、3,924 条新增反思。附录 B.4 说明部分回合还包含脚本化、物理检查的回臂过程，不把全部数据称为纯自主。 |
| Dr. GRPO | 104 个仿真任务、200 次更新、240 H200（160 learner/80 inference），16 个同场景同版本回合构成一组，优势为奖励减组均值、不除标准差。终点任务评分给推理、动作及切换 token 共享回报，视觉编码器冻结，更新 KL <0.01、策略滞后最多一轮；训练配方已写入论文，公开 GitHub 训练与 RL 代码仍待发布。 |

## 实验与评测

### 正式论文中的真机与仿真（不可混用分母）

| 评测 | 论文报告 | 如何理解 |
| --- | --- | --- |
| [RoboCurve RoboDojo-RC Tier 1](https://robocurve.org/) 真机 YAM | 6 项×20 次，53.5% 平均里程碑分数，32 s/次（中位28 s） | 非整任务成功率；论文称 19 个系统中最快、开放权重最高。官网当前公开表未核到 Ora 该行，结果按论文历史快照引用。 |
| [XDOF Ember-0](https://benchmarks.xdof.ai/ember-0) 真机 YAM | 16 项×30 次，44.7% 子任务完成，3.07 min/次，平均预测 0.13 s | 严格整任务仅 10.8%（论文 Astra 6.3 为 52.7%）；平均延迟非 deadline 通过率。 |
| [RoboColosseum](https://robocolosseum.ai/) 真机 YAM | 论文称 2026-12 Open track 无微调的开放权重策略领先 | 排名不代表独立 G1 真机验证；榜单动态部分未独立复核分数。 |
| ABC 29 个仿真任务 | 263/580 → 421/580（BF16）；FP8 400/580 | 同分布训练任务族、20 个种子；成功须达到并保持至结束。BF16 同场景 168 新成功、10 退化；FP8 为 149/12。 |
| 75 个桌面推理仿真任务 | 157/1500 → 543/1500（10.5%→36.2%） | 49/75 至少一个种子成功，四个棋类仍为零；不能称作 49/75 全部试验成功。 |
| 九个视觉语言基准 | Qwen3.5-9B 70.3%，中训练 64.2%，RL 后 65.5% | 保留了部分基础能力，但并未无损继承；OCRBench -9.6pp、RoboSpatial -19.4pp。 |

论文图 4（SGLang、batch=1）：B200 NVFP4 58.1 ms、H200 FP8 80.5 ms、RTX PRO 6000 NVFP4 107.9 ms 中位动作请求延迟；策略与 drafter 权重合计 BF16/FP8/NVFP4 为 20.3/12.7/10.4 GiB，不含运行时缓存，8 GB RTX 3070 无法直接承载该组合，且非其已验证架构。中位数小于 166.7 ms 不是每块按时到达的证明。

终点奖励还造成一个工程反例：主动结束从 62.4% 降至 3.8%，模型倾向保持目标直到超时；对共同成功的 251 个 FP8 对照回合，245 个更早首次达到目标。首次成功、末态保持、主动结束、按时交付必须分别统计。仿真 7 个 Tier 2 工具调用 agent 有不同训练先验（Ora 同分布，Agent 零样本）、观测（RGB vs RGB-D）、停表仿真及时间上限，不应从二者结果推出通用模型优劣。

### 既有官网评测与延迟口径

- 官网同初态对照：29 项 ABC 仿真、每项 20 个固定起点，强化学习前后 **263/580（45.3%）→421/580（72.6%）**；104 项仿真总体是 20.2%→46.3%。另报 FP8 400/580（69.0%），不可与主结果混用，也不是室外或真机成功率。
- 单请求延迟图：NVIDIA B200、TensorRT-LLM BF16 + DFlash2，五 token 动作块中位数 **58.6 ms**（72 次，包含观测预填充），中途推理文本的解码中位数 **78.8 ms**（54 次，预填充后开始计时）。两者统计区间不同，不是电机端到端延迟。
- 终点奖励要求一直保持目标到回合结束；作者观察到强化学习后模型倾向保持不动而非主动结束。任务验收应另计停止可靠性与过期动作。

## 工程实践

官方 README 报告上下文 100 万 token（约 5–10 分钟连续交互），双臂动作在 167 ms 步进预算的设置下按 30 Hz 执行。30 Hz 是动作发布／播放的节拍，不等于每秒 30 次完整模型推理；验收还需观察延迟分位数、掉块、过期观测和停止行为。仓库提供 ABC 无界面评测、仿真 playground 和 YAM 双臂部署入口；默认示例可在种子固定的仿真试验先测。公开配方指定 Hopper／Blackwell 等硬件，不能据此宣称消费卡可达到同一频率。

### 源码运行时序

固定提交下核查 `ora/playground/server.py` 的观测、路由和动作块接收，以及 `ora/playground/station_server.py` 的队列和回传路径。以下是启用流水线的工位，不是默认 lockstep 时序。

```mermaid
sequenceDiagram
    participant P as Playground Pilot
    participant M as 流式模型服务
    participant S as StationServer
    P->>S: 请求拍摄和本体状态
    S-->>P: 返回相机帧与状态
    P->>M: 发送带序号的 observation
    M-->>P: route 与匹配当前回合的 action_chunk
    P->>S: execute 提交动作与 pipeline 设置
    S->>S: adapter.submit 排队并开始播放
    S-->>P: 在块开始时回传下一次观测
    P->>M: 动作继续执行时提交新观测
```

### 演示与部署入口不是同一个

[公开 Space](https://huggingface.co/spaces/Amazon-FAR/Ora)是可提交图像或视频来交互的网页演示，不是在浏览器里直接操作真机。YAM 实机与仿真工位分别有[公开部署说明](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/docs)。部署条件与报告中的 30 Hz 播放频率不要混作网页响应速率。

## 2026-12-22 架构趋同与社区部署优化：从观点到证据

Haoru Xue 在 [12 月 22 日原帖](https://x.com/HaoruXue/status/2135411290185347467)（UTC）转引 liang su 的 [FlashRT Jetson AGX Thor 演示](https://x.com/liangsu325045/status/2135143829330334118)：Ora 的原生离散动作和语言推理共享自回归栈，让既有 LLM 工程生态参与机器人模型优化。作者感叹社区先于团队优化基础设施；这是作者观点，不是独立量化比较。X 正文直读受限，原帖及被引用帖完整文本通过公开镜像复核，见[出处记录](../../sources/blogs/haoru-xue-ora-architectural-convergence-20261222.md)。

截至 12 月 30 日，Ora 官方 README 的固定快照 `edfbb63d` 已明确列出第三种流式推理后端 [FlashRT](https://github.com/amazon-far/Ora/blob/edfbb63d40c59485881d1b31450fa4d9b0e82d81/serving/flashrt/README.md)，除 SGLang、TensorRT-LLM 外可直接选用 `--engine flashrt`。这是已公开接口的事实，不等于所有 LLM 优化自动兼容。当时训练、RL 与技术报告入口均标 Coming soon；本次已找到正式论文，现有训练/RL 代码入口仍待发布。

**社区 Thor 文档中的测量（不是原帖给出的新增真机成功率）：** 同一 Jetson AGX Thor（MAXN、1575 MHz）、官方 NVFP4/FP8 混合策略及 DFlash2-NVFP4、ABC Crank 仿真客户端，60 个 5-step 块，`count_one_into_opaque_box` 种子 0，实时钟。

| 客户端指标 | 官方 TensorRT-LLM（Thor 补丁） | FlashRT | FlashRT exact FP8 |
|---|---:|---:|---:|
| 动作请求 p50 / p95 / p99 | 420 / 423 / 978 ms | 164 / 174 / 429 ms | 217 / 220 / 540 ms |
| 首次请求（起始推理） | 1497 ms | 827 ms | 894 ms |
| 60 块墙钟时间（理想动作播放 10 s） | 28 s | 13 s | 15 s |
| 队列耗尽的迟到块 | 60/60 | 59/60 | 59/60 |

164 ms 是动作请求中位数，约为官方基线的 1/2.56；不是 p99 或电机往返，也不能据此认证 30 Hz 持续无空转。实际块播放窗口 166.7 ms，提前一帧请求时可用 133.3 ms；**两个后端均未能维持队列**。另设 lockstep 的六任务 16 回合对照为 10/16→11/16（仿真，非实时钟真机测试），两侧都有上下文耗尽错误；同板仿真长回合约两分钟触发 72°C 热保护。

工程侧并非仅把一个模型文件交给通用框架：FlashRT 将混合 Qwen3.5 解码器、视觉编码、动作采样/FSQ 解码、DFlash2 推理保留为独立阶段，使用固定缓冲/CUDA graph、Thor SM110 算子和 FA4；默认只把动作阶段部分 FP8 投影副本改成 NVFP4，数值会改变，不把低精度模式称为 bitwise 等价。官方当前文档列出 RTX 5090、RTX PRO 6000 Blackwell、H100/H200、A100/A800 和 Thor 的特定量化组合；明确不含任意 RTX、BF16 或其它型号。固定来源和验证边界见[官方/社区源码归档](../../sources/repos/amazon-far-ora-flashrt-20261230.md)。

### 新后端入口与时序

```mermaid
sequenceDiagram
    participant L as Ora serving/flashrt/run.sh
    participant S as Ora serving/flashrt/serve.py
    participant N as FlashRT-Nexus examples/ora_robot/serve.py
    participant M as FlashRT OraThor
    participant C as Ora station client
    L->>S: 解析 GPU、preset、权重路径
    S->>N: 校验 pinned 版本与精度后运行后端入口
    N->>M: 构造工位会话
    C->>N: 三路相机、本体状态与观测请求
    N->>M: observe 后选择 route
    alt reasoning
        M-->>N: think_spec 或 think 推理轮次
        N-->>C: 文本推理
        C->>N: 重新提交观测
    else action
        M-->>N: act 与 FSQ 生成动作块
        N-->>C: 5 x 20 动作块
    end
```

新后端仍用 Ora 原有流式协议和工位时钟，默认不改变动作定义。模型接口、调度与控制接口要分别验收；不要把新后端阶段耗时与原 B200 测量的统计口径混合。

## 与其他工作对比

[南洋理工 RoMA-27B](paper-roma-vlm-policy.md) 后训练于 5,000 个合成环境，输出带标定的操作原语并按轮读取反馈。Amazon Ora 的实机数据、原生动作 token 和连续控制部署是另一条路线，不复用对方成功率或训练配方。

## 局限

项目公开了代码、BF16／FP8／NVFP4 策略权重及 DFlash2 draft 模型，仓库与各检查点发布页按 Apache-2.0 标注。论文已经公开训练配方与附录超参数，但截至 2027-01-02 固定 README 的 Training/RL 仍是 Coming soon；不能据此声称完整训练数据或训练实现已公开。本页未运行模型、仿真或真机；论文验证的是 YAM 双臂，不能将社区 G1 视频外推为论文全身控制结果。

## 关联页面

- [Reflex](./nikitamounier-reflex.md)：独立研究原型及对 Ora 动作压缩与循环记忆的分析，不能将两者视为同一模型或官方复现。

- [FAR-1 Manipulation](amazon-far-1-manipulation.md)：2026-12-16 公告所述的操作头依然走连续 flow；离散动作是后续计划，不能把 FAR-1 的扫码结果归给 Ora。

- [机器人策略学习](../methods/robot-policy-learning.md)
- [AI 模型推理与服务](../methods/ai-model-serving-inference.md)：区分每次请求、调度、量化与物理动作时限。
- [VLA 纵深路线 Stage 4](../../roadmap/depth-vla.md)：真实部署验收时记录队列是否耗尽。
- [双臂操作](../tasks/bimanual-manipulation.md)
- [RoMA-27B](paper-roma-vlm-policy.md)

## 参考来源

- [正式论文及评测、附录核对](../../sources/papers/ora_arxiv_2612_49210.md)。

- [官方 GitHub](https://github.com/amazon-far/Ora) · [检查点](https://huggingface.co/collections/Amazon-FAR/ora-6b20afcb4bc1fc17457e350c) · [官方演示入口](https://huggingface.co/spaces/Amazon-FAR/Ora)。
- [作者主页正文与评测核查](../../sources/sites/amazon-far-ora.md)。
- [固定快照与核查范围](../../sources/repos/amazon-far-ora-roma.md)。
- [Haoru Xue 原帖与引用链核查](../../sources/blogs/haoru-xue-ora-architectural-convergence-20261222.md)。
- [FlashRT 官方接入、Thor 原始报告及实现](../../sources/repos/amazon-far-ora-flashrt-20261230.md)。

## 推荐继续阅读

[Ora 官方技术说明](https://ora-omni.github.io/#approach)。先看长任务里什么时候输出推理、什么时候输出动作，再回到代码对照动作块提交与下一帧采样。

先对照官方 playground 的 `lockstep` 与实机时钟，再读 StationServer 的块开始采样、排队和执行完成回传。

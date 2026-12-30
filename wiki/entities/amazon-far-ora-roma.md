---
type: entity
project_id: amazon-far-ora-roma
project: https://ora-omni.github.io/
code: https://github.com/amazon-far/Ora
repository_owner: amazon-far
tags: [repo, robot-policy, bimanual-manipulation, action-token, long-context]
status: complete
updated: 2026-12-30
original:
  - ../../sources/sites/amazon-far-ora.md
  - ../../sources/repos/amazon-far-ora-roma.md
  - ../../sources/repos/amazon-far-ora-flashrt-20261230.md
sources:
  - ../../sources/sites/amazon-far-ora.md
  - ../../sources/repos/amazon-far-ora-roma.md
  - ../../sources/repos/amazon-far-ora-flashrt-20261230.md
  - ../../sources/blogs/haoru-xue-ora-architectural-convergence-20261222.md
related:
  - ../methods/robot-policy-learning.md
  - ../methods/ai-model-serving-inference.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-roma-vlm-policy.md
summary: "Amazon FAR 的 Ora 是 9B ROMA 模型，用同一条长上下文自回归序列交替产生视觉语言推理和机器人动作 token。"
---

# Amazon FAR Ora：实时长上下文机器人动作模型 | Real-Time, Long-Context Robot Intelligence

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

## 实验与评测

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

截至 12 月 30 日，Ora 官方 README 的固定快照 `edfbb63d` 已明确列出第三种流式推理后端 [FlashRT](https://github.com/amazon-far/Ora/blob/edfbb63d40c59485881d1b31450fa4d9b0e82d81/serving/flashrt/README.md)，除 SGLang、TensorRT-LLM 外可直接选用 `--engine flashrt`。这是已公开接口的事实，不等于所有 LLM 优化自动兼容。训练和 RL 入口仍标 Coming soon；技术报告亦待发布。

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

项目公开了代码、BF16／FP8／NVFP4 策略权重及 DFlash2 draft 模型，仓库与各检查点发布页按 Apache-2.0 标注。技术报告仍待发布，不能由配置推断完整训练流程或训练数据已发布。本页没有跑推理或真机。

## 关联页面

- [Reflex](./nikitamounier-reflex.md)：独立研究原型及对 Ora 动作压缩与循环记忆的分析，不能将两者视为同一模型或官方复现。

- [FAR-1 Manipulation](amazon-far-1-manipulation.md)：2026-12-16 公告所述的操作头依然走连续 flow；离散动作是后续计划，不能把 FAR-1 的扫码结果归给 Ora。

- [机器人策略学习](../methods/robot-policy-learning.md)
- [AI 模型推理与服务](../methods/ai-model-serving-inference.md)：区分每次请求、调度、量化与物理动作时限。
- [VLA 纵深路线 Stage 4](../../roadmap/depth-vla.md)：真实部署验收时记录队列是否耗尽。
- [双臂操作](../tasks/bimanual-manipulation.md)
- [RoMA-27B](paper-roma-vlm-policy.md)

## 参考来源

- [官方 GitHub](https://github.com/amazon-far/Ora) · [检查点](https://huggingface.co/collections/Amazon-FAR/ora-6b20afcb4bc1fc17457e350c) · [官方演示入口](https://huggingface.co/spaces/Amazon-FAR/Ora)。
- [作者主页正文与评测核查](../../sources/sites/amazon-far-ora.md)。
- [固定快照与核查范围](../../sources/repos/amazon-far-ora-roma.md)。
- [Haoru Xue 原帖与引用链核查](../../sources/blogs/haoru-xue-ora-architectural-convergence-20261222.md)。
- [FlashRT 官方接入、Thor 原始报告及实现](../../sources/repos/amazon-far-ora-flashrt-20261230.md)。

## 推荐继续阅读

[Ora 官方技术说明](https://ora-omni.github.io/#approach)。先看长任务里什么时候输出推理、什么时候输出动作，再回到代码对照动作块提交与下一帧采样。

先对照官方 playground 的 `lockstep` 与实机时钟，再读 StationServer 的块开始采样、排队和执行完成回传。

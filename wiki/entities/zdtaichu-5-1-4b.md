---
type: entity
project_id: zdtaichu-5-1-4b
repository_owner: Taichu-AI
tags: [repo, robot-use-agent, multimodal, embodied-ai, reinforcement-learning]
status: complete
updated: 2026-12-23
project: https://taichu-ai.github.io/ZDTaichu5.1-4B/
code: https://github.com/Taichu-AI/ZDTaichu5.1-4B
weights: https://huggingface.co/TaichuAI/ZDTaichu5.1-4B
original:
  - ../../sources/sites/zdtaichu-5-1-4b.md
  - ../../sources/repos/zdtaichu-5-1-4b.md
  - ../../sources/models/zdtaichu-5-1-4b.md
sources:
  - ../../sources/sites/zdtaichu-5-1-4b.md
  - ../../sources/repos/zdtaichu-5-1-4b.md
  - ../../sources/models/zdtaichu-5-1-4b.md
  - ../../sources/datasets/zdtaichu-5-1-rua-sft.md
  - ../../sources/datasets/zdtaichu-5-1-rua-rl.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-pyrua-coder.md
  - ./dataset-zdtaichu-5-1-rua-sft.md
  - ./dataset-zdtaichu-5-1-rua-rl.md
summary: "ZDTaichu 团队的物理世界理解和长程机器人使用智能体：语言模型生成 Python 工具调用，PyRUA 执行 VLA 技能或末端控制并返回观测；公开通用权重、后训练代码、两类数据和仿真评测入口。"
---

# ZDTaichu5.1-4B：物理世界理解与长程机器人操作

**英文：** ZDTaichu5.1-4B: A Multimodal Foundation Model for Physical World Understanding and Long-Horizon Embodied Action

## 一句话定义

用同一多模态因果语言模型输出推理、任务计划及 Python 机器人控制程序，通过 PyRUA 执行器做闭环操作。它是 **RUA 高层决策模型**，并不直接以固定频率生成电机角度。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| RUA | Robot-Use Agent | 会调用机器人接口并根据执行反馈调整的智能体 |
| EEF | End Effector | 末端执行器 |
| VLA | Vision-Language-Action | 视觉语言条件下的动作模型 |
| SFT | Supervised Fine-Tuning | 对已标注的有效模型回合做监督学习 |
| RL | Reinforcement Learning | 通过执行反馈优化策略 |
| GAE | Generalized Advantage Estimation | 估计各次请求的训练优势 |

## 核心信息

- **发布方：** ZDTaichu Team（Taichu-AI / TaichuAI），2026 年 12 月发布；官方 BibTeX 将技术博客列为引用入口。
- **模型结构：** Qwen3.5-4B 语言解码器（混合注意力）、C-RADIOv4-H 动态分辨率视觉编码器、Pixel Shuffle 压缩及 MLP 投影、多模态位置编码 M-RoPE；模型配置位置上限 262144 token，不表示常规操作必用这么长的上下文。
- **交付：** [HF 模型](https://huggingface.co/TaichuAI/ZDTaichu5.1-4B)、[ModelScope 镜像](https://modelscope.cn/models/TaichuAI/ZDTaichu5.1-4B)。[RUA-SFT](./dataset-zdtaichu-5-1-rua-sft.md) 公开 24,607 条仿真轨迹、612,671 个监督轮次与 593,858 张图像，覆盖四套环境。[RUA-RL](./dataset-zdtaichu-5-1-rua-rl.md) 公开 LIBERO 和 RoboTwin 的 11,891 个训练与验证起点，在线 rollout 时才生成交互轨迹。

## 为什么重要

把语言决策与技能/运动执行分开，模型可以在不换权重的情况下改任务指令和调用不同执行原语。训练数据也不是传统固定频率动作轨迹，而是有观测、推理、代码、执行反馈的多轮交互。

## 核心原理

1. 多图及视频经视觉编码、压缩与跨模态投影，和文字、工具上下文拼入自回归解码器。
2. 语言模型按子目标生成代码，可调用已有 VLA 技能，也可通过末端姿态/位移与夹爪工具直接控制；执行器和仿真负责实际运动。
3. 反馈用来核查子目标、纠正抓取与插入误差、重新规划；执行失败不能只看模型说成功。
4. 作者技术文章描述故障回合中挖掘经仿真验证的恢复段与子目标示范，并做跨环境 SFT 和异步在线 RL。**公开 RL 快照**仅有分别启动 LIBERO/RoboTwin 的训练入口，README 明确当前清理后已移除混合环境训练，奖励政策也改版且未在 GPU 完成复验；不把发布代码的每个参数倒推为原成绩条件。

```mermaid
flowchart LR
  I["任务指令、图像/视频、反馈历史"] --> E["视觉编码与语言解码"]
  E --> C["生成计划和 Python 工具调用"]
  C --> H["PyRUA Harness"]
  H --> V["VLA 技能"]
  H --> D["直接末端控制"]
  V --> S["仿真/机器人"]
  D --> S
  S --> F["观测与执行结果"]
  F --> I
```

## 评测与对比

| 作者报告的仿真协议 | LIBERO-PRO | RoboTwin 2.0 | RoboCasa365 | RoboDojo 完成度 / 成功率 |
|---|---:|---:|---:|---:|
| 通用权重，调用 VLA | 85.00% | 64.00% | 46.80% | 未列 |
| 通用权重，Direct EEF | 83.10% | 41.60% | 14.80% | 25.28 / 17.62% |
| 未公开的 RoboDojo 专项权重 | — | — | — | 38.77 / 34.17% |

- **LIBERO-PRO。** 作者的 PyRUA 对齐表中，With VLA 的 85.00% 对照 GPT-6 Astra 88.00%、PyRUA-Lean Coder v0.1-4B 37.40%。Direct EEF 的 83.10% 对照 GPT-6 Astra 82.00%、Fast RUA-27B* 83.00%。在同一 Direct EEF 表的 RoboTwin、RoboCasa 和 RoboDojo 列，Astra 数值更高。
- **RoboDojo。** 通用模型所在的 Direct EEF 表列 Astra 58.20 / 51.62%、Fast RUA-27B* 22.03 / 17.33%。专项表列 Astra (direct control) 28.97 / 22.48%、Fast RUA-27B 6.39 / 4.00%，且专项模型的记忆与长程子集完成度为 71.00 和 36.13。作者未给出两表基线差异的完整逐回合协议，分别读取每张表内的对照。
- **视觉问答。** 64.57 分是五项空间具身问答在作者所列六个具身模型中的最高均值。71.06 分是十四项通用与空间问答均值，同表的 DeepSeek-V4.1-Flash 与 Kimi-K3 分别为 72.34 和 76.02。

### 公开的复测协议

发布代码 `1bba98b` 的标准清单包括 LIBERO-PRO 的 4 个 swap suites × 10 任务 × 5 seeds、RoboTwin 2.0 的 50 个 `demo_randomized` 任务 × 5 个预验 seeds，以及 RoboCasa365 Target50 × 5 seeds（`CoffeeSetupMug` 的 seed 4 换为 6）。另有 800 行的 LIBERO-PRO 清单，入口用 `--manifest` 指定。RoboDojo 走独立的 `run_robodojo.sh` 与 RoboHarness，seed 2 有 210 个子集案例和 2100 个完整案例，并固定上游布局资产版本。

PyRUA-Lean 默认用 `cells`、按需索取图像、每回合最多 100 次调用（RoboCasa 复合任务 200 次），同时输出按清单和按有效结果计算的成功率。上表是官方技术博客和模型卡的汇总。公开材料没有逐项绑定所用清单、分母和模型 API 快照，无法从汇总分数还原成功次数。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant R as evaluation/run_eval.py
  participant P as pyrualean play / play_episode
  participant O as openai_runtime.run_openai_agent
  participant A as 模型 Chat Completions API
  participant T as arms.ArmToolkit
  participant S as robot adapter / 仿真后端
  R->>P: 用清单中的任务与 seed 启动子进程
  P->>S: host.boot 初始化仿真及所需服务
  P->>O: 传入任务提示、图像与工具契约
  loop 直到终止或耗尽预算
    O->>A: 发送对话、观测与工具定义
    A-->>O: 返回 tool_calls
    O->>T: execute_tool 分发 Python 单元
    T->>S: 经 robo 调用允许的技能或末端原语
    S-->>T: 可请求的观测与执行反馈
    T-->>O: 追加工具结果
  end
  P->>S: backend.solved 检查环境成功
  P-->>R: 写入 result.json
  R->>R: 汇总 summary.json
```

`--primitives full` 允许加载冻结的 VLA 技能。`no-vla` 从提示中去掉对应技能、在执行时拒绝这类调用，保留末端位姿与夹爪原语。LIBERO-PRO 在此模式保留仿真与 SAM3，RoboTwin 和 RoboCasa 走仅仿真的启动分支。

## 工程实践

- `--plan` 不运行仿真；`--smoke` 最多四场、每场 300 秒和八个模型回合，适合先核对 SDK。验收记录须含模型版本、VLA 开关、任务 seed、结果 JSON、缺失/基础设施失败、全清单与有效结果两种成功率。
- SFT 支持数据验证及 dry-run，RL 需要已运行的 Ray 集群、匹配的 vLLM/Megatron 和仿真资源，不能只装 verl 就开训。公开模型仓的 HF API 记录 BF16 safetensors 5,652,353,536 个参数值，文件合计 11,304,890,108 字节（约 10.53 GiB）；“4B”是发布命名，**不是整套权重只需 8GB**。RTX 3070 8GB 无法完整 BF16 常驻，量化或卸载还需实际验证。

## 局限

官方展示双夹爪试管摆放与滴管协作、双灵巧手移液，以及七片拼图组装，并提供视频与回放。`harness/Real/` 目前只有占位文件，README 将真机脚本列为待发布。公开材料未给出重复试验分母、硬件对照或实时延迟表。

| 资产 | 发布状态与许可 |
|---|---|
| 训练与仿真源码 | GitHub Apache-2.0，保留 MS-SWIFT、verl、PyRUA-Lean 与 RoboHarness 的许可和通知。RPent 另行获取，其 Apache-2.0 源码许可与独立下载的模型权重、仿真资产分别核对。 |
| 通用权重与自定义推理代码 | HF 公开且无需申请。模型卡列明 Qwen3.5-4B 上游 Apache-2.0 和 C-RADIOv4-H 上游 NVIDIA Open Model License Agreement，HF 快照未提供独立 LICENSE 文件。 |
| RUA-SFT | CC BY-NC 4.0，数据卡与 LICENSE 另列仿真基准和轨迹生成模型的上游条款。 |
| RUA-RL | CC BY-NC 4.0，LICENSE 另列 LIBERO 与 RoboTwin 2.0 条款。 |
| RoboDojo 专项权重、真机部署脚本 | 专项权重未公开，真机脚本待发布。 |

本次实测两种 LIBERO-PRO 模式的 `--plan`，验证清单和运行配置能生成。仿真 rollout、GPU 训练和真机运行未执行。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md) 与 [具身智能体评测](../methods/embodied-agent-benchmarking.md)：执行契约和评测分母。
- [PyRUA-Coder](./paper-pyrua-coder.md)：共享执行框架的上游机制。
- [RUA-SFT](./dataset-zdtaichu-5-1-rua-sft.md)、[RUA-RL](./dataset-zdtaichu-5-1-rua-rl.md)：多轮监督与在线环境起点是两类产物。
- [智能体机器人 Stage 2](../../roadmap/depth-agentic-robotics.md)与[具身测评 Stage 3](../../roadmap/depth-embodied-eval.md)：分别对照执行接口和复测协议。

## 参考来源

- [官方技术博客](../../sources/sites/zdtaichu-5-1-4b.md)
- [训练和执行源码归档](../../sources/repos/zdtaichu-5-1-4b.md)
- [模型卡及权重元数据](../../sources/models/zdtaichu-5-1-4b.md)

## 推荐继续阅读

对照[上游 PyRUA-Lean 实验](https://dagroup-pku.github.io/PyRUA-Lean/docs/papers/pyrua-lean/)，看同一规划器和原语条件下，逐工具调用与 Python 单元执行分别怎样计量。

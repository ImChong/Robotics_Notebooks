---
type: entity
project_id: flashrobo
project: https://xiyuanyang45.github.io/FlashRobo/
code: https://github.com/xiyuanyang45/FlashRobo
status: complete
updated: 2026-12-07
tags: [paper, robot-use-agent, manipulation, inference, reinforcement-learning]
summary: "FlashRobo 让 27B VLM 直接输出末端动作 JSON，通过成功门控的短推理训练、专用 DFlash2 草稿模型与双 B300 融合内核降低决策开销。"
original:
  - ../../sources/papers/flashrobo-technical-report.md
sources:
  - ../../sources/papers/flashrobo-technical-report.md
  - ../../sources/sites/flashrobo.md
  - ../../sources/repos/flashrobo.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-policy-learning.md
  - ../tasks/manipulation.md
  - ./paper-pear-robot-use-rl.md
---

# FlashRobo：让视觉语言模型直接推理并输出机器人动作 | FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning

## 一句话定义

FlashRobo 让微调后的 Qwen3.8-27B-PEAR 读取相机帧和机械臂状态，推理后每轮输出一个末端位姿和夹爪命令；加速的是这条推理链，并非用另一套动作头替代模型。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLM | Vision-Language Model | 在本工作中直接输出动作 JSON |
| GRPO | Group Relative Policy Optimization | 用同一场景内的相对奖励更新策略 |
| MTP | Multi-Token Prediction | 草稿模型提出多个 token，主模型成组验收 |
| TP2 | Two-Way Tensor Parallelism | 主模型张量分片到两张 GPU |
| TTFT | Time to First Token | 首 token 等待，不等同于解码时间 |

## 为什么重要

视觉语言模型的操作吞吐不仅取决于 GPU。把等待写成「输出 token 数 × 每步耗时 ÷ 每步接受 token 数」，可以分别判断是模型想得太久、草稿猜得不准，还是解码调度开销太大。

## 核心原理

1. **减少生成量。** 对每个场景采八条轨迹。成功轨迹之间按生成 token 与决策次数的加权总成本比较；组内成功不超过一半时不惩罚长度，以免把偶然成功的长轨迹也压掉。按轮次计费，减少把长推理拆成更多动作的动机。
2. **提高草稿接受率。** DFlash2 用主策略自己的 rollout（含失败）学习预测后续 token。五层草稿模型每次提议七个候选，主模型验证；用同一策略比较时，平均每步接受 4.06 个 token，通用草稿为 3.20，PEAR 团队后续重训版为 4.04。
3. **降低解码步耗时。** 在两张 B300 上用 NVFP4 权重、BF16 KV 缓存和 TP2 融合内核。相同权重、草稿和硬件下，论文报告单步 4.6 ms 对 SGLang 的 8.2 ms。短 prompt（≤16k）解码 1,012–1,160 token/s，不含 prefill；整回合 replay 计入 prefill 为 803–880 token/s。

## 流程总览

```mermaid
flowchart LR
    A["PEAR-27B"] --> B["仿真 rollout：同场景比较成功轨迹的开销"]
    B --> C["GRPO 与 LoRA 后训练"]
    C --> P["FlashRobo-27B"]
    B --> D["从机器人 rollout 训练 DFlash2 草稿"]
    P --> E["NVFP4 与 TP2 融合服务"]
    D --> E
    V["相机帧、机械臂状态、回合历史"] --> E
    E --> J["文字推理与下一步末端动作 JSON"]
    J --> I["仿真 harness：逆运动学执行"]
    I --> V
```

## 源码运行时序图

核对版本：`a49d1bcf43bcba869a949ce69043b6bf63616cfa`。图对应 BF16 成功率评测。加速服务是另一入口 `3_deployment/megakernel_tp2/serve.sh`，从打过补丁的 PEAR 调用其 `deploy/run_server.sh`，不被下图中的默认评测脚本调用。

```mermaid
sequenceDiagram
    participant E as evaluation/scripts/eval_libero.sh
    participant C as _common.sh / run_benchmark
    participant H as PEAR examples/eval/eval_libero.sh
    participant V as Ray rollout worker / vLLM
    participant S as PEAR LIBERO harness / MuJoCo
    E->>C: 选择 LIBERO 与回合清单
    C->>H: 传入模型、MAX_RESPONSE、prompt 模式和输出目录
    H->>V: 启动本评测的 BF16 rollout 服务
    loop 未终止的回合
        S->>V: 本轮图像、状态与累积上下文
        V-->>S: 推理文本和动作 JSON
        S->>S: IK 执行、追加观测、检查成功或预算用完
    end
    H-->>C: 写 val_dumps 和 sim 回合日志
```

## 实验与评测

- **128k 回合预算（BF16 仿真）：** FlashRobo / PEAR 在 LIBERO 为 74.3% / 71.6%，RoboDojo 为 69.5% / 71.3%，LIBERO-Pro 为 63.6% / 62.6%，RoboLab-120 为 33.3% / 31.7%。论文与 π₀.₅ 的 10.3 个百分点差值来自 LIBERO-Pro 的外部公开基线；原 LIBERO 上 π₀.₅ 为 96.9%。
- **256k 附录：** 四个基准的 FlashRobo 成功率依次为 74.5%、69.5%、63.7%、35.4%，PEAR 为 72.5%、72.6%、63.4%、36.7%。FlashRobo 平均生成量仍是 PEAR 的 0.47–0.63 倍；成功率优势随预算放宽缩小，RoboDojo 的配对差值区间跨零。预算计入后续追加观测，报告的生成 token 数不计观测。
- **决策速度口径：** LIBERO 中位估算 0.73 s（1.37 Hz），含首 token 等待、不等于关节控制频率。18.2→1.3 s 指相对未加速 PEAR 的推理耗时分解估算；对已加速 PEAR 是约 3.4×。附录所称 RoboDojo 30 秒内成功 51% 对 7%，是按记录回合重新计时，失败也计入分母，不是新的在线闭环计时。

## 与其他工作对比

[PEAR](./paper-pear-robot-use-rl.md) 提供能直接输出末端动作的策略基座；FlashRobo 以长度门控和解码加速减少等待，未改变每轮只输出一个末端目标的接口。与 [FlashVLA](./paper-flashvla.md) 的流式动作块不同，这里的草稿批量预测的是文本 token，不能当作一次生成多步动作。

## 结论

FlashRobo 证明了缩短文字推理与提高解码速度可以叠加，但不能把仿真回放换算的决策速率写成真机实时控制。

- 复现先固定回合预算、提示词和任务划分，并分别记成功率和超预算率。
- 对比服务端时单列 prefill、解码、动作执行与长尾，不用短上下文 TPS 代表全回合。
- 若需要动作连续性或真机部署，单独验证逐位姿控制、慢决策和底层安全回退。

## 工程实践

官方提供 BF16 策略、NVFP4 和 DFlash2 检查点。复现结果表从 `evaluation/` 的小样本模式验证回合链路；复现速度则走 `3_deployment/`。两者依赖不同 PEAR 固定版本，不要混用环境。仅执行了作者的六项 CPU 奖励测试和 shell 语法检查，未下载权重或运行 GPU、模拟器、真机。

## 局限与风险

全部任务结果来自仿真，RoboLab-120 的「未见机械臂」也是仿真设置；只验证一种 27B 基座，四卡 TP 未测。上下文不主动裁剪，长回合可能耗光 token；回合级长度奖励不能保证每一步都快。除 RoboLab 外，FlashRobo 与 PEAR 的提示模板不同，不能将成功率变化全部归因于长度奖励。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md) · [机器人策略学习](../methods/robot-policy-learning.md) · [机器人操作](../tasks/manipulation.md)
- [PEAR](./paper-pear-robot-use-rl.md)：基座与评测框架；[VLA 纵深路线 Stage 4](../../roadmap/depth-vla.md)：部署与整合。

## 参考来源

- [报告正文与 256k 附录归档](../../sources/papers/flashrobo-technical-report.md)
- [官方项目资源](../../sources/sites/flashrobo.md) · [固定版本源码](../../sources/repos/flashrobo.md)

## 推荐继续阅读

- [作者附录 A4–A5：回放计时与实验局限](https://xiyuanyang45.github.io/FlashRobo/appendix.html)

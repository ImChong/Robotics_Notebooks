---
type: entity
project_id: dexmal-dm1-flash
project: https://www.dexmal.com/blog/dm1-flash
code: https://github.com/dexmal/opendm
weights: https://huggingface.co/Dexmal/DM1-Flash
code_scope: DM1-Flash release documentation and inference API; DM0.5 uses separate implementation and checkpoint
project_distinction: DM1-Flash is the new 5B model, not DM0.5
tags: [vla, dexmal, flow-matching, manipulation, foundation-model]
status: complete
updated: 2026-12-29
summary: "5B 具身模型把视觉推理与连续控制统一在一个策略内，采用跨本体 TCP 表示与专家纠正在线学习。"
original: ../../sources/papers/dexmal-dm1-flash-report.md
sources:
  - ../../sources/papers/dexmal-dm1-flash-report.md
  - ../../sources/blogs/dexmal-dm1-flash.md
  - ../../sources/repos/dexmal-dm1-flash-opendm.md
  - ../../sources/models/dexmal-dm1-flash.md
related:
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
  - ./dexmal-dm05.md
---

# DM1-Flash：迈向灵巧智能

[技术报告](https://dexmal.github.io/opendm/paper/DM1-Flash-Towards-Dexterous-Intelligence.pdf) · [技术博客](https://www.dexmal.com/blog/dm1-flash) · [OpenDM](https://github.com/dexmal/opendm) · [模型权重](https://huggingface.co/Dexmal/DM1-Flash) · [G1 微调权重](https://huggingface.co/Dexmal/DM1-Flash-LocoManiLab)

## 一句话定义

原力灵机（Dexmal）2026-12-28 发布的机器人基础模型，以 4B 视觉语言主干和 800M 连续动作专家联合学习具身推理与多机型操作；5B 为约数。

## 英文缩写速查

| 缩写 | 英文 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| CoT | Chain of Thought | 思维链 |
| TCP | Tool Center Point | 工具中心点 |
| CFM | Conditional Flow Matching | 条件流匹配 |
| SFT | Supervised Fine-Tuning | 监督微调 |
| KV | Key-Value | 注意力键值缓存 |
| SR | Success Rate | 成功率 |

## 为什么重要

只学动作往往不显式学到目标选择、布置规则和失败原因；仅由语言模型规划则可能每个动作耗时较长。DM1-Flash 让思维链条件化连续动作，同时保留不生成思维链的推理路径，兼顾不同任务的响应需求。

## 核心原理

- 示范包含百万小时以上具身数据，来源含第一视角视频、UMI、真实及仿真轨迹，并与多模态语料共同训练；并非百万小时均为真机操作。数据通过录制完整性、时间同步、运动异常及任务描述一致性等检查。
- 标注先依据当前及过去观测核实状态，再以未来片段推断本段意图；不得把未来成功写入当前事实。先独立分析候选再匹配目标，添加反事实指令和布局。Thinking 描述推理，Answer 只描述本动作窗，不把全局目标与本段动作错误配对。
- TCP 原点设在近闭合指尖名义接触点中间，+X 沿接近方向，+Y 沿张合方向，+Z 为叉积。当前位姿作为整块动作共同参考，预测相对平移旋转与开度变化，下一次重规划才更新锚点；不是逐步相邻增量。不同机型需适配工具坐标、校准及运动学。
- 主干生成 CoT，动作专家以条件流匹配将噪声变为动作块。动作损失对主干表征 stop-gradient，语言和动作监督共同训练但不等于动作损失端到端更新 VLM。在线阶段 1564 个 MuJoCo/Isaac Sim 任务中由可访问特权状态的专家干预，将成功纠正段混入离线数据更新动作专家（监督 CFM，不是强化学习）。
- 每次模型调用复用八层全注意力 KV，50 步块经十步 Euler 生成，只执行前缀后重新观测。Thinking 用最多六次历史推理的匹配续写做 speculative decoding，前缀验证和缓存同步；Non-Thinking 重用相同图像特征。

```mermaid
flowchart LR
  A["多视角历史及当前图像 + 指令"] --> B["4B VLM"]
  B --> C["Thinking + Answer 或直接上下文"]
  C --> D["800M action expert / CFM"]
  D --> E["50 步相对 TCP 动作"]
  E --> F["按实测状态转绝对 TCP 或 IK"]
  F --> G["执行前缀与重新观测"]
  G --> A
```

## 实验结果与对照

以下均为作者报告，未独立复现：

| 评测 | 条件 | 结果 |
|---|---|---|
| 内部真机 178 任务 | 3 布局，534 trials，无任务专项微调 | Thinking 336/534 = 62.92%；无思维链 54.87%；DM0.5 24.16%，Skydive 34.27%，GPT-6.3 Astra 74.16% |
| 内部真机耗时 | 只统计成功试验均时 | 64.25 s，Skydive 264.71 s，Astra 1028.37 s；计入失败后每小时成功 24.86、3.94、2.26 |
| 八机型真机 | 每机型同一 78 任务 | 较 DM0.5 平均成功率提高 37.34pp；异构 SO101+NexArm 23.08% 成功、49.49% 完成度 |
| RoboChallenge Zero | 8 真机任务，每项 5 次 | 35.00%，全部 trial 平均 166.13 s，GPT-6.3 Astra 70.00% |
| LIBERO-PRO / RoboLab | 零样本仿真 40×5×50 / 120任务 | 75.14% / 61.25% |
| RoboDojo-Sim | 零样本 42 任务，五维宏平均 | Score 44.41，SR 35.03% |
| LocoManiLab | G1 仿真、原子和组合各独立 SFT | 234任务平均 50.26%，100 已见任务三档域随机化平均 80.57% |
| 13 视觉语言基准 | 零样本等权平均 | 76.39（非操作成功率） |

显式思考总体提升 8.05pp，并非每项更好，擦拭/铺展/拉动下降。跨机型评测中 DOS W1、ALOHA、Franka 出现在训练数据中，另四种有类似平台少量数据，仅异构配对未见。1×4090 推测解码加速 1.68×，全部 312 稳态 replay 相对基线输出逐位一致；4×4090 视觉特征重用24/26请求、组合优化约减8%单次调用延迟；8×H100 对应基线中位延迟降 40.4%/47.2%。这是作者推理重放测量，不是控制环频率或 RTX3070 实测。

## 工程实践

公开模型卡的推理客户端以同步图像、指令、robot_type、state_space 以及实测 state 调用 Dexinf HTTP /v1/infer；PiperX 三视角顺序 head/left_wrist/right_wrist、关节输入 14 维，返回 50×14 绝对 TCP 目标（各臂自己的基座坐标系）。服务端与模型内部相对 TCP 表示不同，实测 state 用于转换和可选 IK。会话 step 在 30 Hz 动作时间轴计数，并不表示单次推理达 30 Hz。部署执行前仍需独立校验时序、坐标/单位、可达性、停止和异常处理。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant C as HF infer.py 客户端
  participant S as Dexinf API（README 契约）
  participant M as DM1 模型
  C->>C: 校验视角数量与 state 宽度
  C->>S: POST /v1/infer mode robot state images
  S->>M: 编码上下文与动作生成（报告描述）
  M-->>S: 相对动作块
  S-->>C: actions 与可选 thinking/answer
```

公开客户端实测四项离线编码/校准验证通过，未连接服务端或驱动机器人。首版 README 指定 Docker runtime-0.1.0、CUDA12.8 兼容驱动及 4090/RTX PRO6000/H100，示例验证 4090，H100 此 release 仅 GPU 检测。Dexinf Rust/CUDA 仓当前 404，不能声称已通读实现。模型单 safetensors 21.598 GB，未验证 8GB GPU 可运行；SFT recipe 尚未公开。

### 12 月 28 日晚发布的第二条推理路径（12 月 29 日核对）

基础 HF revision [24a21c8](https://huggingface.co/Dexmal/DM1-Flash/tree/24a21c80013804ff6ea03bf0ffcb58ac13561721) 新增实验性 vLLM-Omni OpenPI WebSocket 服务说明，Dexinf 镜像升级 runtime-0.1.1。旧、新 revision 的模型 LFS 指针、infer.py、config.json、norm_stats.json、generation_config.json 逐字节一致；README 变化，不是新训练权重。

- vLLM-Omni 单 GPU TP=1，CUDA 13.0 兼容驱动；Hopper SM90 有专用优化，其他 GPU 回退 BF16，未测 RTX3070。仅支持单观测 PiperX 双臂，三路同步 480×640 RGB、14维状态与指令；可选 seed、enable_cot（默认 False），输出 float32 50×14 绝对 TCP（米、弧度、夹爪米）。OpenPI WebSocket 仅返回动作，不含关节输出、历史帧、批处理或其他本体 profile；无碰撞检查与跟踪控制。
- 官方文档给出镜像 digest 与健康检查，尚未启动容器或运行推理。与 Dexinf HTTP 客户端是不同的服务契约，不宜混用。

## 局限与风险

训练语料完整性、模型内部真实推理和真机泛化未独立复现；动作块速度不等于硬件安全或任务时延。真实世界成功/进展/耗时的分母各异，避免跨表直接比较。新机器人及异构组合需独立适配；G1 微调仿真不是 G1 真机零样本。OpenDM 现主仓旧 Python 模型代码仍属 DM0.5，DM1 的模型权重及 HTTP 调用代码已发布，完整训练和服务端源码不应混称。

## 关联页面

- [VLA](../methods/vla.md)
- [动作分块](../methods/action-chunking.md)
- [操作任务](../tasks/manipulation.md)
- [前代 DM0.5](dexmal-dm05.md)

## 参考来源

- [技术报告归档](../../sources/papers/dexmal-dm1-flash-report.md)
- [技术博客归档](../../sources/blogs/dexmal-dm1-flash.md)
- [OpenDM 发布源码范围](../../sources/repos/dexmal-dm1-flash-opendm.md)
- [模型元数据与客户端](../../sources/models/dexmal-dm1-flash.md)

## 推荐继续阅读

- [DM1-Flash 官方报告](https://dexmal.github.io/opendm/paper/DM1-Flash-Towards-Dexterous-Intelligence.pdf)

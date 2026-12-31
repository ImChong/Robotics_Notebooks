---
type: entity
project_id: gamma-zero
arxiv: "2612.44265"
project: https://gamma0-robotics.github.io/
code: https://github.com/Gamma-Robot/Gamma-Zero
weights: https://huggingface.co/GammaRobotics/Gamma-Zero
tags: [paper, wam, humanoid, loco-manipulation, gamma-robotics, teleai, nwpu, fudan, sjtu]
status: complete
updated: 2026-12-31
summary: "Gamma-Zero 以交互专家作为视觉到全身运动的单向信息瓶颈，让粗交互预测与细全身运动共同去噪，再由高频控制器跟踪。"
original:
  - ../../sources/papers/gamma-zero-2612-44265.md
sources:
  - ../../sources/papers/gamma-zero-2612-44265.md
  - ../../sources/repos/gamma-zero.md
  - ../../sources/sites/gamma-zero-project.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/generative-world-models.md
  - ./paper-echo-bfm.md
  - ./paper-locomanilab.md
  - ./paper-humanoidarena.md
  - ./gamma-brain.md
---
# Gamma-Zero：粗到细的人形移动操作世界动作模型

[论文 v2](https://arxiv.org/abs/2612.44265v2) · [项目](https://gamma0-robotics.github.io/) · [代码](https://github.com/Gamma-Robot/Gamma-Zero) · [权重](https://huggingface.co/GammaRobotics/Gamma-Zero)

## 一句话定义

S2 预测未来视频和手物交互，S1 仅通过交互隐藏状态读取视觉信息并生成协调运动，S0 跟踪身体动作并同步手指命令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 联合预测世界和动作 |
| DiT | Diffusion Transformer | 去噪专家 |
| FK | Forward Kinematics | 腕部几何一致性 |
| HOI | Human Object Interaction | 人物交互任务 |
| BF16 | Bfloat16 | 混合精度推理 |

## 为什么重要

同一双手交互可由不同站姿、落脚和身体运动实现。分开保留可跨人/机器人共享的交互表征，与必须依赖机器人本体的运动表征，可充分利用无全身关节标签的第一人称数据。不同于 [Gamma-Brain](./gamma-brain.md) 的已有 Bench2Dex 条目，Gamma-Zero 的6.5B报告明确了新架构；没有作者证据将两者视作同一模型或确认此前5B/JEPA/20Hz宣传。

## 核心原理

- S2 5B 视频专家（Wan2.2）+1B交互专家，S1 0.5B运动专家。论文交互 A=双腕9×2、根9、手6×2，共39；M=根9+体关节29，共38。根局部位移、偏航增量与倾斜连续表示。视频未来状态与 A 互相注意，A 的 hidden state 单向传给 M。S0 真实 ECHO 50Hz。
- 10,000小时人类视频预训练 S2，1030小时有配对重定向全身运动 mid-training S2+S1，再用 KODA 与真机遥操作针对任务微调。共享 flow matching，根轨迹和 FK 后双腕几何一致性约束；预训练64 H100×168h，mid16×72h，非低成本从零训练。
- 论文10步联合去噪、BF16、编译、三流速度余弦≥0.99时复用一次；预测未来视频不解码成RGB。异步更新参考，连续学习循环是设想（评测不采用）。公开仿真 sampler 未确认该速度复用实现。

## 流程总览

```mermaid
flowchart TD
    O["RGB + 语言 + 本体"] --> V["S2 Video Expert"]
    O --> A["S2 Interaction Expert"]
    V <--> A
    A --> M["S1 Whole Body Motion Expert"]
    M --> C["S0 高频身体跟踪"]
    A --> H["同步手部命令"]
    C --> R["机器人"]
    H --> R
    R --> O
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant L as run.sh
    participant S as benchmark server
    participant P as Policy.step 或 predict
    participant E as VAE
    participant M as GammaZero.velocities
    participant R as SONIC simulator
    L->>S: run_eval.route 选择 benchmark
    R->>S: RGB 状态和任务请求
    S->>P: 调用策略
    P->>E: 编码当前图像
    E-->>P: 当前 latent
    loop sample_joint 配置步数
        P->>M: noisy video/action/motion 与上下文
        M-->>P: 三流速度场
        P->>P: flow step 与 pin 当前 latent
    end
    P-->>S: action32 与 motion64 后处理
    S-->>R: 公开仿真控制命令
```

## 工程实践：论文和公开接口分开

| 量 | 论文方法表示 | 固定公开仿真代码 |
|---|---|---|
| 交互输出 | 39/步 | 32/步（18腕+14手） |
| 全身运动输出 | 38/步（根9+关节29） | 64/步 SONIC latent |
| 本体 | 根倾斜、腕和手 | 38（18+6+14） |
| 预测 | 联合10步去噪 | 48步未来；Arena 单任务8/10/15去噪步，前缀20；Loco 10步 |
| 执行器 | 实机 ECHO 50Hz | 仿真 SONIC / SONIC v1.1 |

公开仿真 Arena 的64维 latent 加2个开闭命令为66维输出，Loco 使用单独仿真客户端；1.0417Hz 是 Loco 配置的推理请求频率，不是电机环。不得直接拿公开 checkpoint 作39维或38维实体关节输出。

## 评测与对比

| 条件 | Gamma-Zero | 对照 / 说明 |
|---|---:|---|
| LocoManiLab 234任务等权 | 49.3% | Xiaomi 47.9%，非单一checkpoint，seen85.1%/unseen23.5%/新场景12.7% |
| HumanoidArena 独立单任务 | 85.0% | WB-WAM81.91%；357/420 |
| HumanoidArena 多任务 | 74.76% | Kimodo72.14%；314/420（不含 agent-based 对比） |
| 实机 G1 四任务各十次 | 75.0% | Xiaomi 52.5%，30/40 vs21/40；任务专门微调 |
| 去 egocentric pretrain/mid-training/放开 M 直接视觉 | 36.0/32.8/37.7% | 完整49.3% |

实机 ZED Mini 头部 RGB、BrainCo Revo 2双手、RTX4090、ECHO50Hz；两项扰动恢复仅为例示。归档CSV自行重算548个成绩行，234任务等权49.316239%，与作者描述一致；未独立跑仿真。

## 2026-12-31 官方榜单与修订复核

- 论文 [v2](https://arxiv.org/abs/2612.44265v2) 与已通读的 v1 共21页；完整 PDF 抽取文本逐行差异仅为 arXiv 版本日期和封面 Date，正文、公式/表格文本无变化。未逐像素比较原图。原核心结论不变。
- [HumanoidArena 官方榜](https://humanoidarena.github.io/#leaderboard) 截至榜单标记 2026-12-29，SONIC 单任务 85.00%、多任务 74.76%，分别领先所列同训练模式的模型。单任务 HOI 三任务 81.67%（RAX agent 79.43%），HSI 87.50%（RAX 97.50%），七任务总体 RAX 89.76% > Gamma-Zero 85%。RAX 是按任务最大探索预算编译程序，训练方式不同；不表述为七任务全模型第一。
- [LocoManiLab 官方榜](https://locomanilab.github.io/leaderboard.html) 最新15项 policy generalization 总体：DM1-Flash 50.3%、Gamma-Zero 49.3%、XR-1 47.9%，Gamma-Zero 排第二；官网另列 DR 平均71.5%（DM1-Flash80.6%），不混为同一指标。论文 49.3% 为特定仿真协议；榜单更新与论文对照集不同。
- 训练报告为 10,000 h 人类视频预训练与 1,030 h 有配对 motion 的 mid-training，另有任务微调数据；不能从宣发的“数万/数千小时”推断额外独立训练样本或 GData-System 全量开放。12月31日代码新增社区二维码而非训练或真机部署入口。

## 结论

把交互与全身参考明确分层比笼统用单一 latent 解决所有动作更利于跨数据监督，但不能直接视为跨本体通用。

- 先判断数据是否有身体标注再决定训练哪一层。
- 公开版本与论文动作空间不同，部署以实际 checkpoint/config 与 tracker 契约为准。
- 区分未见场景与训练内任务，见过任务高分不代表泛化解决。
- 公开仿真 checkpoint 非论文 ECHO 真机部署包；重量级推理在RTX3070 8GB 无法直接完整加载 BF16 原始权重。

## 局限与风险

代码和文档 CC BY-NC 4.0；上游依赖单独许可。全部模型约125GiB，单模型约12.17GiB另加VAE 2.63GiB和运行开销；未确认预训练数据全量开放、训练代码和官方真机部署脚本。异步延迟、缓存策略和真机安全交接需独立验收。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [ECHO](./paper-echo-bfm.md)
- [LocoManiLab](./paper-locomanilab.md)
- [HumanoidArena](./paper-humanoidarena.md)
- [Gamma-Brain 的独立早期证据](./gamma-brain.md)
- [移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)

## 推荐继续阅读

- [官方 artifact 指南](https://github.com/Gamma-Robot/Gamma-Zero/blob/b9dacb77707760ffa8b831f18464ab053128b71f/docs/ARTIFACTS.md)

## 参考来源

- [论文归档](../../sources/papers/gamma-zero-2612-44265.md)
- [项目与权重归档](../../sources/sites/gamma-zero-project.md)
- [源码与成绩审计](../../sources/repos/gamma-zero.md)

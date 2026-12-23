---
type: entity
project_id: paper-swiftwam
arxiv: "2612.29342"
doi: https://doi.org/10.48550/arXiv.2612.29342
project: https://dagroup-pku.github.io/SwiftWAM/
code: https://github.com/DAGroup-PKU/SwiftWAM
weights: https://huggingface.co/Laplx/SwiftWAM
status: complete
updated: 2026-12-23
tags: [robotics, generative-world-models, action-chunking, pku]
summary: "在冻结视觉特征上滚动预测远近两组未来槽，以近端计划驱动逆动力学动作解码。"
original: ../../sources/papers/paper-swiftwam.md
sources:
  - ../../sources/papers/paper-swiftwam.md
  - ../../sources/sites/swiftwam.md
  - ../../sources/repos/swiftwam.md
  - ../../sources/models/swiftwam.md
related:
  - ../methods/generative-world-models.md
  - ../methods/action-chunking.md
---

# SwiftWAM：从零训练的滚动多跨度潜状态世界动作模型 / SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation

## 一句话定义

SwiftWAM 在冻结视觉特征上滚动预测远近两组未来槽，再结合近端计划与当前机器人观测生成动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| WAM | World-Action Model | 将未来视觉计划与动作生成接成一条策略链 |
| WM | World Model | 预测未来主视角的潜特征 |
| IDM | Inverse Dynamics Model | 从当前观测和预期状态推断动作，本文用流匹配实现 |
| NFE | Number of Function Evaluations | 描述采样时的模型求值步数，稳定滚动阶段用一次引导后的 Euler 更新 |
| CFG | Classifier-Free Guidance | 利用有条件与无条件预测的差异强化语言条件 |
| C2R | Clean-to-Randomized | 从标准示范训练条件转向随机化仿真评测的 RoboTwin 协议 |
| FP8 | 8-bit Floating Point | 真机加速配置使用的八位浮点格式 |
| BF16 | Bfloat16 | 未编译真机计时配置使用的十六位浮点格式 |

## 为什么重要

级联世界动作模型每次都重建整段未来，会增加相机到动作的等待。SwiftWAM 让近端计划跨周期细化，用少量远端槽表达任务走向，并让异步动作解码复用上一轮计划。

| 核心信息 | 内容 |
| --- | --- |
| 论文版本 | arXiv:2612.29342v1，2026-12-17 |
| 作者 | Hao Chen、Guodong Lv、Kewei Zhang、Wenbo Huang、Yintianrun Zhang、Daquan Zhou（通讯作者） |
| 机构 | 北京大学（Peking University），v1 六位作者均标注该机构 |

## 方法与核心原理

- **训练边界。** 从随机初始化训练流匹配世界模型和独立的腕视角 Flow-IDM。世界模型第一阶段用主视角历史和语言，第二阶段加入当前腕部视角。RoboTwin 第二阶段加当前帧 `t+0` 特征规范化槽，以干净渲染特征作为目标；LIBERO 可配独立单帧规范化器。预训练 DINOv2-S 或 DINOv3-S 和 Flan-T5-Large 都冻结。世界模型用未来特征监督，Flow-IDM 用真实近端未来特征和动作标签独立训练。
- **滚动多跨度。** 近端是未来第 1–8 帧，远端在 LIBERO 为第 16、24、32 帧，在 RoboTwin 再加第 48、64 帧。首个决策以四步同步采样初始化缓存；以后按绝对帧时间平移复用预测，缺失槽可借邻近缓存。训练混合单调错峰与同步噪声，推理把近端估计放在较干净的起点、较远的估计放在接近噪声的起点，再批量做一次引导后的 Euler 更新。CFG 启用时涉及有条件和无条件预测。
- **Flow-IDM。** 动作头读取近端计划、近期主视角、当前腕部和本体状态。语言只经由世界模型进入动作链，远端槽在世界模型内提供上下文。常用配置从八帧近端计划生成 16 步动作块，仿真主表每次执行前两步再更新。
- **历史记忆。** SwiftWAM-Hist 从整条已观测回合采样至多 64 个历史帧，保留首帧，对每帧做空间池化，至多得到 1,024 个带时间标记的历史 token。历史提供已消失的线索，远端缓存传递后续目标，动作端仍读取近端计划。
- **异步关键路径。** 同步版按编码、世界模型更新、动作解码串行运行。论文的 Async 在首轮之后以平移一帧的上一轮近端计划和当轮腕部、本体观测解码，发出动作后再更新世界模型。新一轮依赖缓存及时就绪。B20Z、批大小 1、编译 BF16 的 RoboTwin DINOv2-S 条件下，作者报告决策 p50 从 50.7 ms 降至 36.7 ms（异步 DINOv3-S 为 37.5 ms）。

### 流程总览

```mermaid
flowchart TD
  cams["主视角与腕部图像"] --> vision["冻结 DINO"]
  lang["指令"] --> textEnc["冻结 Flan-T5-Large"]
  vision --> context["主视角历史与当前腕部"]
  context --> wm["世界模型：单步更新远近槽"]
  textEnc --> wm
  prev["上一轮远近槽缓存"] -->|"平移并加噪"| wm
  wm --> curr["下一轮远近槽缓存"]
  wm -->|"同步：当前近端计划"| head["腕视角 Flow-IDM"]
  prev -->|"异步：平移近端计划"| head
  vision -->|"近期主视角与当前腕部"| head
  state["本体状态"] --> head
  head --> act["执行动作块前几步，获取新观测"]
```

## 评测与对比

以下数值均为论文 v1 作者报告，本次核对原表与发布文件。

### RoboTwin 2.0 C2R

表 1 的官方协议覆盖 50 项任务，各任务分别评估 100 个 Easy 与 100 个 Hard 回合，共 10,000 回合。主表 SwiftWAM 使用冻结 DINOv2-S。3D 增强用同一动作轨迹在变化外观的场景下重渲染，3D 同数据对照如下。

| 模型 | Easy | Hard | 平均 |
| --- | ---: | ---: | ---: |
| SwiftWAM | 85.36% | 72.10% | 78.73% |
| SwiftWAM-Async | 84.22% | 72.58% | 78.40% |
| GAWM-X | 81.80% | 65.42% | 73.61% |
| LiLa-WAM-X | 79.56% | 65.72% | 72.64% |
| π₀.₅ 同数据微调 | 68.98% | 58.68% | 63.83% |

同步版比同数据 π₀.₅ 高 14.90 个百分点。X 对齐约 0.48B 世界模型参数，另一个分组比较 0.61B 可训练参数的单 IDM SwiftWAM（76.95%）和 0.86B 的 LiLa-WAM-X2（73.15%）及 GAWM-X2（65.19%）。表中 clean 与 2D 配置的同步/异步平均分别为 47.94%/48.52% 和 60.95%/59.89%。作者引用的 Phoenix 79.48% 与 GE-Act 2.0 85.01% 属跨来源对照，78.73% 的结论范围是同协议的训练数据分组。

### LIBERO-Para 与改写鲁棒性

- **标准训练。** 0.85B SwiftWAM 在官方 LIBERO-Para 4,092 个回合得 80.7%，无改写训练增强。表 2 的标准数据对照包括 ResWAM 78.7%、LaWAM 75.4%、π₀.₅ 70.1%、Rolling-WAM 69.7%；Fast-WAM 54.0% 属 2D 训练组。多初始态变体 Para† 单列，SwiftWAM 标准组为 78.6%。
- **增强训练。** 仅加 2D 图像增强的 SwiftWAM 为 82.8%。加入约 3.1 万条合成渲染演示及文字改写后，同步 95.5%、异步 97.1%，同合成数据微调的 π₀.₅ 为 95.0%。测试扰动与训练合成扰动有重叠。相同合成配置下异步版 LIBERO-Plus 为 80.4%、PRO-Pos 为 36.0%，改写成绩无法代表视觉和空间布局泛化。
- **机制。** §5.3 将改写表现归因于语言引导的世界模型与语言盲动作头组合；改用任务编码时，配对 Para† 试验从 95.4% 降至 88.2%。相同冻结 Flan-T5 的 GSR-ParaVLA 在 2D 组为 70.9%，提示编码器选择无法单独解释差距。

### MIKASA-Robo-VLA 隐藏线索

表 3 共 14 项任务、每项 100 个回合，使用相同官方评测种子流，并包括五项构造的可见线索对照。SwiftWAM-Hist 的 DINOv3-S 配置（世界模型 55.8M）在五项 GAR-Hid 得 66.4%，可见线索 64.9%，全 14 项 51.4%。作者复现的 MME-VLA 在 GAR-Hid 为 21.0%，无记忆 π₀.₅ 为 14.7%，DINOv2-S 版 SwiftWAM-Hist 为 54.8%。固定单动作头的消融中，全回合历史加远端槽为 59.7%，去远端槽为 36.5%，仅近期八帧为 25.8%。在三项 RC-Long 上，主 DINOv3-S 配置为 12.3%，低于 π₀.₅ 的 18.0%。

### 单张 RTX 4090 真机

表 5、图 4 与附录 A 使用 24 GB RTX 4090 和 COBOT MAGIC 双臂平台。表 5 真机计时条件为批大小 1、CFG=1；模型规模包含 DINO，Flan-T5 文字嵌入离线计算。决策频率对应 30 Hz 动作指令流每次消耗的步数；120 Hz 是线性插值后的执行频率。

| SwiftWAM-Async 配置 | 每次执行 | 策略频率 | 客户端请求 p50 |
| --- | ---: | ---: | ---: |
| 0.89B、3 IDM、未编译 BF16 | 4 步 | 7.5 Hz | 51.8 ms |
| 0.63B、1 IDM、编译 FP8 + CUDA Graphs | 2 步 | 15 Hz | 13.3 ms |
| 0.63B、1 IDM、TensorRT FP8 + 跨步去重 | 1 步 | 30 Hz | 7.5 ms |

最快配置的请求 p95 为 8.7 ms，IDM 服务回复 4.6 ms、后台 WM 更新 19.4 ms。7.5 ms 衡量客户端请求而非完整策略周期。69 次试验包含传送带堆叠 9/15、静态递送 14/15、移动手递送 20/32、双臂清理 6/7。附录 A 的任务设置为传送带用编译 BF16、3 IDM、4 步、CFG=3；递送和清理用单 IDM FP8、2 步、CFG=1。任务成功率应按这些设置解释。

## 结论

**SwiftWAM 的主要取舍是在世界模型内保留远端任务线索，同时用紧凑近端计划和新鲜观测快速解码动作。**

1. 调参时用相同 IDM 和评测数据对照近端与远近联合配置，并检查光靠增大世界模型能否达到相同收益。
2. 比较改写鲁棒性时，分别记录标准、纯视觉增强和合成数据，注明训练集中的改写或布局扰动。
3. 记忆任务同时测隐藏线索、可见线索和长时序任务，区分观察历史和未来槽缓存带来的收益。
4. 部署时分别测相机到动作、后台更新、策略刷新与插值频率，并记录缓存对齐、执行步数和延迟尾部。

## 工程实践

公开策略接口通过 `policy_args` 选择同步或 Async（`idm_stale="obs"`）。模型卡的 RoboTwin 输入为主视角、双腕与 14 维关节状态，输出关节位置目标；LIBERO 输入为主视角、单腕与末端/夹爪状态，输出 7 维末端增量与夹爪动作。接入前对齐图像方向、256 × 256 输入预处理、本体状态和动作尺度，由外部环境执行每块前 `exec` 步并获取新观测。

## 源码运行时序图

对应官方 README 的 Python 循环与仓库 `f6a7fd1` 的实际调用顺序。公开 Async 会先生成主机侧动作数组，在同一次调用内提交世界模型更新，再把动作返回给外部循环。论文真机的先下发和后台调度见原文图 2(c)。[代码核对与固定版本入口](../../sources/repos/swiftwam.md)

```mermaid
sequenceDiagram
  autonumber
  participant Env as README 环境循环
  participant Policy as policy.Policy
  participant WM as model.WM 与 fm
  participant IDM as idm.Net
  Env->>Policy: text_row 提交指令
  Policy->>Policy: encode.text_encoder 编码
  loop 每次决策
    Env->>Policy: step 提交观测与指令索引
    Policy->>Policy: encode 并更新历史
    alt 同步
      Policy->>WM: rolling 调用 msroll 或首轮 rollout
      WM-->>Policy: 返回计划并写入缓存
    else Async
      Policy->>Policy: rolling_pre 平移缓存并准备噪声
      opt 回合首轮
        Policy->>WM: rollout 同步初始化计划
        WM-->>Policy: 冷启动计划
      end
    end
    Policy->>IDM: 近端计划和传感器特征
    IDM-->>Policy: 返回动作块
    opt Async
      Policy->>Policy: 动作拷回主机生成数组
      Policy->>WM: roll_commit 更新世界模型缓存
    end
    Policy-->>Env: 返回动作块，可启用时间集成
    Env->>Env: env_step 执行前 exec 步
  end
```

## 局限与风险

- **公开发布范围。** MIT 仓库包含训练、同步/Async 策略和仿真训练数据构建流程。Hugging Face 提供 RoboTwin 3D 与 LIBERO 合成数据检查点。LIBERO DINOv3-S 编码器另有访问与许可要求。
- **复核边界。** 官方仓库明确缺少基准评测套件、SwiftWAM-Hist、真机运行栈和 LIBERO 合成演示生成器。发布检查点可用于自备循环，完整论文结果仍依赖作者的评测和运行条件。本次仅静态核对代码及模型清单，未复跑。
- **实验范围。** RoboTwin/LIBERO 满规模主表按附录 A 各训练一个种子；论文报告的演示样本、硬件和动作执行协议有限。异步方案下，延迟降低也依赖于缓存计划与当前观测之间的偏差可控。

## 关联页面

- [Generative World Models](../methods/generative-world-models.md) · 生成式潜计划与未来监督。
- [Action Chunking](../methods/action-chunking.md) · 动作块执行、更新节拍与时间集成。
- [WAM 纵深路线](../../roadmap/depth-wam.md) · Stage 2 的级联规划与动作解码。
- [VLA 纵深路线 Stage 4](../../roadmap/depth-vla.md#stage-4-部署与系统整合)

## 参考来源

- [论文 v1 阅读与评测核对记录](../../sources/papers/paper-swiftwam.md)
- [项目页与真机演示归档](../../sources/sites/swiftwam.md)
- [官方源码、入口与开放边界](../../sources/repos/swiftwam.md)
- [发布检查点和许可归档](../../sources/models/swiftwam.md)

## 推荐继续阅读

- 对照图 2、表 1–3、表 5 与附录 A，核查计划时序及不同数据和硬件条件下的指标。[作者原文 v1](https://arxiv.org/pdf/2612.29342v1)

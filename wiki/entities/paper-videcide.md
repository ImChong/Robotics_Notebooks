---
type: entity
project_id: videcide
tags: [paper, world-models, video-generation, planning, diffusion, flow-matching, ntu, cuhk]
status: complete
updated: 2026-12-31
arxiv: "2611.26389"
project: https://kevin-thu.github.io/ViDecide/
code: https://github.com/Kevin-thu/ViDecide
weights: https://huggingface.co/Kevin-thu/ViDecide
original:
  - ../../sources/papers/videcide_arxiv_2611_26389.md
sources:
  - ../../sources/papers/videcide_arxiv_2611_26389.md
  - ../../sources/sites/videcide.md
  - ../../sources/repos/videcide.md
related:
  - ../methods/generative-world-models.md
  - ../methods/agent-planning-feedback.md
summary: "ViDecide 将固定长度视频生成改为因果片段生成及视觉EOS，以高噪声训练和失败噪声到成功续段的CFT强化决策；四项测试SSR宏平均83.8%，双臂RoboTwin-Plan为78.0%，仅视频规划而非机器人动作执行。"
---

# ViDecide：决策中心的因果视频扩散与自停

## 一句话定义

把多步视觉规划当成逐次生成、逐段可验的状态转移，而不是把整个固定时长视频一次去噪，通过学习自停信号和失败噪声的纠正监督提高规则一致性。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CFT | Corrective Fine-tuning | 同一历史下把失败噪声映射到成功替代段 |
| EOS | End of Sequence | 任务结束的视觉红框，而非独立分类头 |
| SSR | Strict Success Rate | 每一步合法且达到目标的成功率 |
| SFT | Supervised Fine-tuning | 监督微调专家视频 |
| RFT | Rejection-sampling Fine-tuning | 只训练通过验收的模型样本 |
| KV | Key–Value | 注意力缓存，保存历史条件 |
| VAE | Variational Autoencoder | 压缩视频为 latent 帧 |
| OOD | Out-of-distribution | 训练布局或难度外的条件 |

## 为什么重要

长视频看似达成目标，并不能说明它遵循了动力学或任务规则。ViDecide 在 Sokoban 发现同一批双向生成视频仅看终态有98.2%成功，但逐状态转移核验只有50.8%。这个差距对于未来视频预演式机器人尤其重要：规划验收应检查过程、结束和可执行控制，而不是终帧观感。

## 核心信息

| 字段 | 内容 |
|---|---|
| 论文 | ViDecide: Teaching Video Diffusion Models to Reason and Plan Step by Step |
| 作者 | Kaiwen Zhang、Yiming Gao、Zeqi Xiao、Xintao Wang、Pengfei Wan、Kun Gai、Xingang Pan |
| 机构 | 南洋理工大学（NTU）S-Lab、KlingAI Research（可灵AI）、香港中文大学（CUHK） |
| 版本 | 2026-11-19 arXiv v1 |
| 输入/输出 | 初始 RGB 图像 + 任务文本 → 16fps 384×384 视觉状态视频 + 红框 EOS；不输出控制指令 |
| 开放性 | 官方训练/推理/规则核验代码及四个 CFT 权重、基准数据公开；非商用许可，依赖 Wan2.2 和 DINOv3；未做 GPU/真机复现 |

## 核心原理

1. **因果生成与终止。** 令 X_i 是 K 个 latent 帧，生成条件只包含前缀 X_<i、首帧和指令；teacher forcing 用干净历史、独立噪声监督当前段。Wan 的时间压缩约4倍，K=1/8 分别对应4/32个视频帧；连续机械臂一个抓放约25帧，故 RoboTwin 选择 K=8，而抽象游戏 K=1更合适。红框 EOS 与画面一起生成，检测器识别首个≥70%红色占比边框；最长80 latent / 320帧（20秒）是视频时间预算而非真实控制周期。
2. **Decision-focused schedule。** 以 x_t=(1-t)x_0+tε、目标速度 ε-x_0 的 flow matching 训练；把 t' 映射为 t=s*t'/(1+(s-1)*t')，s越大目标越常被噪声遮住。训练 shift 10 与推理 shift 5 分开，默认每段5个 UniPC 去噪步，不用 CFG；没有把10当作去噪次数。
3. **CFT。** 当前模型先 rollout，Verifier 标首个错，回溯到之前分支位置并抽样4条续段；只保留走通的分支，然后确定失败/成功首个分歧 d。在共用历史 h_d 下训练失败初始噪声 ε^-_d 到成功片段 X^+_d 的速度场；校正 loss 中 t=1 的概率为0.5，其他 t 按聚焦日程抽样。共享前缀仅条件不计校正 loss，成功后缀常规监督，保留专家数据。这是回归式后训练而不是策略梯度；仍要求可靠 verifier 和至少一条成功续段。
4. **评测。** Maze、FlowFree、Sokoban 专用规则解析，VBVR 六任务中五任务要求最短解；RoboTwin-Plan 的视频由 DINOv3 状态读取、Viterbi 解码、块移动规则及外观判别处理。专家数据通过仿真 BFS 最短规划、抓放原语、录像与校验获得；模型产出的视频并未转换为机器人真实动作再执行。开源 FlowFree verifier 不强制 EOS 才计目标成功，单独统计 eos_detected 才可判断自停。

### 流程总览

```mermaid
flowchart TD
  O["首帧与任务指令"] --> S["历史条件和当前段噪声"]
  E["专家轨迹与视觉 EOS"] --> T["因果 teacher forcing + 高噪声训练"]
  T --> S
  S --> D["扩散片段去噪"]
  D --> V["解码与首个 EOS 检测"]
  V --> Q{"EOS 或长度上限"}
  Q -->|否| H["清洁历史 KV cache"]
  H --> S
  Q -->|是| R["视频规则回放与结果"]
  R -->|失败训练样本| B["定位前分支并重采样成功续段"]
  B --> C["分歧段失败噪声到成功片段的校正"]
  E --> C
  C -. "更新模型" .-> T
  R --> P["规划视频评估"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as demo.py / eval_causal.py
  participant W as Wan wrapper + VAE
  participant R as RolloutEngine
  participant C as video_parser
  participant V as robotwin verifier
  U->>W: 载入模型、文本编码器、VAE，编码首帧
  U->>R: RolloutJob 含 prompt / history / seed
  R->>W: prefill_history，填清洁 KV cache
  loop 直到 EOS 或长度上限
    R->>W: denoise_latent，UniPC 逐段采样
    W-->>R: 当前 latent 段
    R->>W: 写入清洁历史并增量解码
    R->>C: find_eos_frame
    C-->>R: 边框是否达到阈值
  end
  R-->>U: 视频与生成状态
  alt 规则游戏
    U->>C: parse_video，任务成功和 EOS 分别记录
  else RoboTwin-Plan
    U->>V: 独立评分，状态读取及规则和外观判断
  end
```

后训练实际入口为 collect/prepare 脚本与 `train_posttrain.py::NativeRFTTrainer`，读取 `failed_noise_path` 后由 `NativeRFTModel.generator_loss` 注入 fork noise；`collected_rft_mask` 对有效分歧/后缀分配监督，详见[源码归档](../../sources/repos/videcide.md)。

## 评测

Wan2.2-5B 四项常规测试（作者报告，未复现模型）：

| 方法 | FlowFree | Sokoban | VBVR-MultiStep | RoboTwin-Plan |
|---|---:|---:|---:|---:|
| S2PD，表1，共同训练 s=10 | 68.1% | 75.7% | 64.5% | 62.9% |
| Causal SFT，最佳 K，训练 s=10 | 77.9% | 83.0% | 74.8% | 73.9% |
| Causal SFT + CFT | 84.4% | 90.8% | 82.2% | 78.0% |

Fig.1 标准 SFT 使用默认训练 s=5，报告宏平均23.3%→83.8%，S2PD 67.8%。表1 bidirectional 训练 s=10，另有1.1/50.8/22.3/42.6，不能直接混作 Fig.1。RoboTwin-Plan 700测试回合均来自仿真场景；模型卡记录78.0为三个种子平均，机器人未执行生成视频。VBVR 600题采用无相同去色布局的清洁测试集。

| 消融或边界 | 作者报告 |
|---|---|
| 训练 shift 1 / 5 / 10，RoboTwin K=8 | 2.6% / 33.3% / 73.9% |
| RoboTwin CFT vs 整视频 RFT | 78.0% vs 77.9%，差值很小 |
| Sokoban 149个可纠正分歧点，原失败 noise 产生成功替代 | 1.3% → 57.0%；32个新噪声43.8%→67.9% |
| OOD Sokoban 4/5箱，frame-wise SFT→CFT | 51→74% / 37→54% |
| OOD RoboTwin 2×2 Blocks/Hanoi/更长计划，K8→CFT | 36→32% / 18→14% / 26→18%，视觉缺陷增加 |
| 生成成本，RoboTwin 子集 batch1 / 5-step | 3.9秒/整个视频（子集 SSR 82.5%，不等于全量78%） |

## 与其他工作对比

- 表 1 可在训练 shift 同为 10 时比较 S2PD、因果 SFT 和加入 CFT 的结果。图 1 的标准 SFT 使用另一训练 shift，应各自保留原表口径。
- RoboTwin-Plan 中，分段纠正 CFT 和整视频 RFT 的严格成功率接近。选择训练信号时还应看从失败决策处分支的结果，以及三组域外计划中 CFT 后出现的退化。

## 结论

**逐步生成、独立终止与针对失败决策的监督，有助减少视频中的不可行转移，但并不是闭环控制器的安全保证。**

- 读 CFT 前先固定相同骨干、训练预算、shift 和段长，再比较监督信号。
- 验收逐状态合法性与终态达成，另报 EOS 比率、长度超限；不要只看末帧。
- 机器人任务必须再验视频到动作的接口、真实执行后的状态变化与失败恢复。
- CFT 无成功分支就无纠正监督，规则难写或误判时收益可能消失；域外结果应单独看。
- 开放的 CPU verifier 可先做基准验收测试，模型生成及真机需另外资源。

## 工程实践

官方 [代码](https://github.com/Kevin-thu/ViDecide) 及 [权重](https://huggingface.co/Kevin-thu/ViDecide)、[数据](https://huggingface.co/datasets/Kevin-thu/ViDecide-Data)（模型/数据 CC BY-NC4.0，核心代码 S-Lab 非商用）。权重仓约40.78 GB、数据仓约7.69 GB；还需 Wan2.2 和单独门控 DINOv3。官方单视频生成约30GB显存，8GB显卡不满足；可先 CPU 运行 `demo.py --verify` 与 tests。实际读入700/700个 RoboTwin 测试清单样本、六分组数一致，CPU 配置/规则测试58通过4缺数据跳过，两条专家渲染视频经真实 `demo.py --verify` 入口均通过，未下载全量视频/权重，不表示 GPU 推理通过。

## 局限与风险

- 每 benchmark 单独训练，非同一通用机器人模型；规则评估依赖先验任务规则，开放环境难以构造高可靠 verifier。
- 540条测试专家视频通过及140个生成视频>95%人标一致仍非完美物理真值；学习型视觉读状态误差、遮挡和视觉缺陷可能引起误判。
- 原论文 §F 明确真实机器人视频到动作（如逆动力学）留待未来，暂无动作输出接口、真机控制频率或真机部署；生成长度20s不是实际动作周期。
- 数据分布变化下 CFT 强化自生成分支仍可能加重视觉缺陷（RoboTwin OOD）。与外部求解器和 RL 结果只在本实验协议下成立。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [智能体规划与反馈](../methods/agent-planning-feedback.md)
- [WAM 纵深路线（Stage 1）](../../roadmap/depth-wam.md)

## 参考来源

- [论文全文与补充材料核读](../../sources/papers/videcide_arxiv_2611_26389.md)
- [官方项目页归档](../../sources/sites/videcide.md)
- [源码与模型数据归档](../../sources/repos/videcide.md)

## 推荐继续阅读

- [ViDecide 官方项目页](https://kevin-thu.github.io/ViDecide/)
- [GitHub 官方代码](https://github.com/Kevin-thu/ViDecide)

---
type: method
tags: [vam, video-action-model, imitation-learning, vla, flow-matching, manipulation, cosmos, inverse-dynamics]
status: complete
updated: 2026-12-07
date: 2026-05-17
summary: "mimic-video 提出 Video-Action Model（VAM）：用语义–动力学一体的互联网规模视频扩散骨干在潜空间形成视觉计划，再以流匹配动作解码器作逆动力学模型输出机器人动作块，从而把大量样本效率压力从纯 VLA 式静态先验转移到视频表征质量。"
related:
  - ./vla.md
  - ./diffusion-policy.md
  - ./imitation-learning.md
  - ./action-chunking.md
  - ../concepts/video-as-simulation.md
  - ./generative-world-models.md
  - ../tasks/manipulation.md
  - ../concepts/world-action-models.md
  - ../entities/paper-dit4dit-video-action-model.md
  - ../entities/paper-motionwam-humanoid-loco-manipulation-wam.md
  - ../entities/tau0-world-model.md
  - ../entities/mimic-hand-m1.md
  - ../entities/mimic-wearable-u1.md
  - ./defi-decoupled-dynamics-vla.md
  - ../overview/world-models-15-open-source-technology-map.md
  - ../overview/world-models-route-01-cascade.md
  - ../entities/paper-kinogen.md
original:
  - ../../sources/papers/mimic_video_reading_arxiv_2512_15692_mv3.md
sources:
  - ../../sources/papers/dit4dit_arxiv_2603_10448.md
  - ../../sources/papers/mimic_video_arxiv_2512_15692.md
  - ../../sources/papers/shenlan_wm_survey_04_mimic-video.md
  - ../../sources/blogs/wechat_shenlan_world_models_15_open_source_2026.md
  - ../../sources/sites/mimic-video-github-io.md
  - ../../sources/sites/mimicrobotics.md
  - ../../sources/blogs/mimicrobotics_m1_u1_full_stack.md
  - ../../sources/repos/lucidrains_mimic_video.md
---

# mimic-video（Video-Action Model, VAM）

mimic-video 是一类把互联网规模视频生成模型当作操作语义与物理动力学先验的通用操作策略：先在视频潜空间里形成与语言指令一致的视觉动力学计划，再以流匹配动作头输出机器人动作块。

**mimic-video（论文命名）** 将范式称为 **Video-Action Model（VAM）**，并与主流的 **Vision-Language-Action（VLA）**（静态图文预训练骨干 + 机器人微调）对照。

## 一句话定义

用 **预训练视频模型的中间潜表示** 条件化一个 **逆动力学式动作头**，在 **不显式生成完整像素视频** 的前提下完成语言条件下的操作控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VAM | Video-Action Model | 从视频学习并预测动作的模型 |
| VLA | Vision-Language-Action | 视觉-语言-动作多模态基础策略方向 |
| VLM | Vision-Language Model | 视觉-语言多模态理解模型，VLA 的上游 |
| DiT | Diffusion Transformer | 以 Transformer 为骨干的扩散生成架构 |
| WAM | World Action Model | 联合世界模型与动作预测的架构 |
| LoRA | Low-Rank Adaptation | 低秩增量微调，低成本适配大模型 |
| IL | Imitation Learning | 从专家演示学习策略，奖励难定义时的主路线 |
| DP | Diffusion Policy | 用扩散模型生成动作序列的模仿学习方法 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| WM | World Model | 学习环境动态以供想象/规划的世界模型 |

## 为什么重要

- **分工清晰**：把长视野、多模态的「未来长什么样、过程怎么走」尽量交给 **见过海量人类操作视频** 的骨干；把「给定视觉计划后关节怎么动」压缩成 **数据需求更小** 的监督子问题。
- **与 VLA 的互补叙事**：VLA 依赖的 VLM 先验对 **时序物理因果** 不敏感，往往要靠堆机器人数据补动力学；VAM 明确用 **视频模态预训练** 承担这部分归纳偏置。
- **推理路径可调**：通过 **部分去噪** 与 **高噪声 \(\tau_v\)** 默认值，论文给出 **避免逐步像素合成** 仍能保持竞争力的路径，对延迟敏感部署更友好（仍以 profiling 为准）。

## 主要技术路线

- **视频表征先验**：语言条件的 **互联网规模视频扩散骨干**（论文实现为 **Cosmos-Predict2**），在 **潜空间 DiT** 上对未来帧建模；与强调像素 rollouts 的 [Video-as-Simulation](../concepts/video-as-simulation.md) 叙事相邻，但默认把算力花在 **可执行潜计划** 而非高保真预览。
- **动作生成**：**条件流匹配** 训练 **动作 DiT**，以视频骨干第 **\(k\)** 层在噪声水平 **\(\tau_v\)** 下的隐状态为条件，本体与动作块作序列 token；生成式动作建模与 [生成式模型基础](../formalizations/generative-foundations.md) 中的 diffusion / flow 视角一致。
- **与 WAM 文献坐标**：若把「未来结构 + 动作」放在同一对象里讨论联合分布，可对照 [World Action Models](../concepts/world-action-models.md) 的 taxonomy；mimic-video 的工程取舍是 **冻结视频骨干 + 边际动作采样**。
- **联合训练对照**：[DiT4DiT](../entities/paper-dit4dit-video-action-model.md) 与 mimic-video 共享 **Cosmos 系 Video DiT + 中间隐状态条件 Action DiT**，但 **端到端联合微调** 两路 DiT 并引入 **三时间步**；其后续 [MotionWAM](../entities/paper-motionwam-humanoid-loco-manipulation-wam.md) 再推到 **实时人形全身 WAM**。

### 视频模型与部分去噪

1. **视频骨干（实现上为 Cosmos-Predict2 系 2B 潜空间 DiT）**  
   条件在 **过去帧潜变量 + 语言**，对未来帧潜序列建模；使用 **条件最优传输流** 在噪声与数据之间插值。

2. **动作解码器（DiT + 本体 token）**  
   将 **本体 \(\mathbf{q}_t\)** 与 **动作块 \(\mathbf{A}_t\)** 编成序列 token；每层 **交叉注意** 到视频骨干在第 **\(k\)** 层、流时刻 **\(\tau_v\)** 下对 **未来噪声潜** 前向得到的 **隐表示 \(\mathbf{h}^{\tau_v}\)**，再 **自注意** 建模动作时序；用 **AdaLN** 注入 **\((\tau_v,\tau_a)\)** 的联合时间编码。训练时对本体 token 随机 **mask** 以降低过拟合。

### 训练日程（论文 §IV-F）

- **视频阶段**：对骨干加 [LoRA](../concepts/lora.md)，用 **机器人域视频** 微调以缩小外观 / 动力学域差。  
- **动作阶段**：**冻结** 视频骨干，仅训练动作头；每个 step **独立采样** \(\tau_v,\tau_a\)，让解码器对多种噪声水平的视频条件鲁棒。

### Oracle 实验读法（论文 §III）

在 **地面真值未来视频** 提取的潜特征上，动作解码器可达 **近饱和成功率** → 论文主张 **控制子问题在高质量视觉计划下「几乎可解」**，因此提升 **视频预测 / 表征** 比单纯加机器人轨迹对边际收益更关键。

## 核心原理

- 视频骨干做流匹配，推理只积分到中间流时刻 \(\tau_v\)，取第 \(k\) 层隐状态条件化动作 DiT；训练时 \(\tau_v,\tau_a\) 独立采样（见上文「训练日程」）。
- 论文表述：控制子问题在高质量视觉计划下近乎可解，瓶颈转向视频表征质量。

## 流程总览

```mermaid
flowchart LR
  obs[多相机图像历史 + 语言指令]
  vid[预训练视频 DiT 骨干<br/>可选 LoRA 域适配]
  z["未来帧潜变量<br/>部分去噪至 tau_v"]
  h["第 k 层隐状态 h^tau_v"]
  dec[流匹配动作 DiT<br/>本体 + 动作块序列]
  act[动作 chunk 输出]

  obs --> vid
  vid --> z
  z --> h
  h --> dec
  obs --> dec
  dec --> act
```

## 源码运行时序图

官方（mimic 团队）暂未在本页来源中给出可运行仓库，下图依据社区非官方实现 [lucidrains/mimic-video](../../sources/repos/lucidrains_mimic_video.md)：无独立 CLI，入口为 `pip install "mimic-video[libero]"` 后按 README「LIBERO training」运行的 Python 脚本（`LiberoDataset` 加 `MimicVideo` 训练循环），推理调用 `MimicVideo.sample`。

```mermaid
sequenceDiagram
    autonumber
    participant U as README训练脚本
    participant D as LiberoDataset
    participant M as MimicVideo
    participant W as CosmosPredictWrapper
    participant T as 视频DiT transformer
    participant A as 动作塔 cross_attn与attn层

    U->>D: LiberoDataset(repo_id) 经 snapshot_download 取 LeRobot parquet 与视频
    D-->>U: get_dataloader 产出 video joint_state actions prompts
    U->>M: model(**batch) 训练前向
    M->>W: video_predict_wrapper(video 带 timestep 与 prompts)
    W->>W: VAE 编码为潜变量 并以 lerp 加噪到随机视频噪声时刻
    W->>T: transformer(noisy_latents encoder_hidden_states timestep)
    T-->>W: hook 缓存的第 extract_layer 层隐状态
    W-->>M: video_hiddens
    M->>A: 动作 token 与本体 token 对 video_hiddens 做 cross_attn
    A-->>M: 预测流 pred_flow
    M-->>U: 流匹配 MSE 损失 loss
    U->>M: loss.backward 后 optimizer 仅更新 action_parameters
    loop 推理 sample 的 Euler 步 默认 16 步
        M->>W: 取 video_hiddens 前缀帧干净 未来帧置最高噪声 sample_flow_trajectory 默认单次前向
        M->>A: forward(actions time) 得 pred_flow
        M->>M: denoised 加 delta 乘 pred_flow
    end
    M-->>U: 反归一化后的动作块 actions
```

图依据：`lucidrains/mimic-video@dfb1133`（2026-12-07 核对），通读了 `README.md`、`mimic_video/mimic_video.py`（`forward` / `sample` / `_flow_ode_solve`）、`mimic_video/cosmos_predict.py`（`CosmosPredictWrapper.forward`）与 `mimic_video/libero.py`；未下载权重、未运行，且该 sha 的 `mimic_video/__init__.py` 导入了仓库中未提交的 `mimic_video.q_planning`，直接 `import mimic_video` 可能失败，需以 PyPI 发布版或后续提交为准。

## 工程实践

- 论文附录的经验设置：视频模型源层 \(k=19\)，上下文 5 帧；\(\tau_v=1\) 为速度与性能的默认折中。
- 论文报告：LIBERO 上仅用约 10% 动作数据即达 VLM 条件解码器的最高成功率；真机双臂仅用单工作区相机，任务数据约 1.5–2.2 小时。
- 部署前仍应自行 profiling 延迟与显存（推断，论文未给出完整部署开销）。

## 局限

- 论文自述：仅单视角视频骨干、尚无统一跨本体大模型、真机任务集有限。
- 附录解释：\(\tau_v\) 接近 0 时隐状态趋于恒等映射、信息量下降，且完全去噪的视频与训练分布存在偏差，因此高噪声条件反而更稳。

## 常见误区或局限

- **误区：VAM 等于「每步都要生成高清操作视频」。**  
  论文强调 **潜空间部分去噪** 与 **\(\tau_v\approx 1\)** 时甚至可用 **单次骨干前向** 支撑一个动作块；完整像素 rollout 主要用于可视化。

- **局限：仍依赖视频骨干质量与域对齐。**  
  Oracle 研究说明 **预测潜特征** 与 **真值潜特征** 差距会直接体现在成功率上；LoRA 微调与数据管线仍是系统工程核心。

- **局限：第三方复现与官方权重。**  
  除论文与官方项目页外，社区有 [lucidrains/mimic-video](../../sources/repos/lucidrains_mimic_video.md) 等实现入口；**生产可用性**需以各仓库 README 与许可为准。

## 与其他页面的关系

- 与 [VLA](./vla.md)：**同一任务接口**（语言 + 视觉 → 动作），但 **预训练骨干模态与动力学先验来源** 不同；适合作为「**先验从哪来**」的选型对照，而非简单替代关系。
- 与 [Diffusion Policy](./diffusion-policy.md)：动作头同属 **生成式 IL** 家族，但 VAM 把 **长视野不确定性** 更多交给 **视频骨干**，DP 常从像素历史直接预测动作分布。
- 与 [Video-as-Simulation](../concepts/video-as-simulation.md)：共享「**视频模型承载物理直觉**」动机；mimic-video 更偏 **潜计划 + 低维控制**，而非把像素 rollout 当可交互仿真器主循环。
- 与 [World Action Models](../concepts/world-action-models.md)：VAM 在文献谱系上接近 **联合建模未来表征与动作**，但实现上通过 **冻结视频骨干 + 边际动作采样** 强调 **可部署分工**。
- 与 [Cosmos 3](../entities/cosmos-3.md)：mimic-video 论文实现依赖 **Cosmos-Predict2 系** 视频骨干；Cosmos 3 为 **全模态 MoT 母平台**（policy / 正逆动力学 / Reasoner 一体），可视为同生态的 **下一代统一栈**。
- 与 [DeFI](./defi-decoupled-dynamics-vla.md)：同属视频先验 + 逆动力学；DeFI 把 **前向（SVD）与逆向（DINO+VQ 自监督）** 预训练 **显式拆开**，并强调逆向模块需与 forward **同等规模** 预训练。
- 与 [mimic hand M1](../entities/mimic-hand-m1.md) / [mimic wearable U1](../entities/mimic-wearable-u1.md)：mimic 产业化 **固定人手形态全栈**（2026-07 博客）——U1 中层示范、M1 顶层真机数据，与 VAM 的 **视频预训练 + 同形态后训练** 叙事一致。

## 推荐继续阅读

- 论文 HTML（方法细节锚点）：<https://arxiv.org/html/2512.15692v2>
- 官方项目页（演示与 BibTeX）：<https://mimic-video.github.io/>
- [Cosmos 3](../entities/cosmos-3.md) — NVIDIA 全模态世界模型平台（Predict2 系后继）
- NVIDIA Cosmos 生态入口（项目页脚注）：<https://developer.nvidia.com/cosmos>

## 参考来源

- [mimic-video 论文摘录（arXiv:2512.15692）](../../sources/papers/mimic_video_arxiv_2512_15692.md)
- [mimic-video 官方项目页](../../sources/sites/mimic-video-github-io.md)
- [lucidrains/mimic-video 社区实现索引](../../sources/repos/lucidrains_mimic_video.md)

## 继续阅读

- 原文通读归档：[mimic_video_reading_arxiv_2512_15692_mv3](../../sources/papers/mimic_video_reading_arxiv_2512_15692_mv3.md)

## 关联页面

- [VLA（Vision-Language-Action）](./vla.md)
- [Imitation Learning](./imitation-learning.md)
- [Diffusion Policy](./diffusion-policy.md)
- [Action Chunking](./action-chunking.md)
- [Generative World Models](./generative-world-models.md)
- [Manipulation（操作任务）](../tasks/manipulation.md)
- [Video-as-Simulation](../concepts/video-as-simulation.md)
- [World Action Models](../concepts/world-action-models.md)
- [DeFI（解耦前向/逆动力学 VLA）](./defi-decoupled-dynamics-vla.md)
- [τ₀-World Model（τ0-WM）](../entities/tau0-world-model.md) — 联合训练视频–动作 + 测试时动作条件仿真（Agibot，5B）
- [mimic hand M1](../entities/mimic-hand-m1.md) — mimic 产业腱驱动灵巧手与数据金字塔
- [mimic wearable U1](../entities/mimic-wearable-u1.md) — 与 M1 1:1 的可穿戴示范采集（umimic）
- [KinoGen](../entities/paper-kinogen.md) — 校准渲染约束视频生成，再把机器人与物体模型拟合到双视角视频，直接得到构型空间移动操作参考

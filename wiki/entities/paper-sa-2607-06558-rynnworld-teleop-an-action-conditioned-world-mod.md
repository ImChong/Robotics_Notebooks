---
type: entity
tags:
- paper
- world-model
- digital-teleoperation
- dexterous-manipulation
- video-generation
- alibaba
- damo-academy
status: complete
updated: 2027-01-02
arxiv: '2607.06558'
venue: arXiv 2026
project: https://alibaba-damo-academy.github.io/RynnWorld-Teleop.github.io/
code: https://github.com/alibaba-damo-academy/RynnWorld-Teleop
summary: 'RynnWorld-Teleop（arXiv:2607.06558v3，香港中文大学 + 阿里达摩院 + 湖畔实验室）基于 Wan2.2-TI2V-5B 提出数字遥操作世界模型：以深度调制 21 关键点 2D 手部骨架视频经 VAE 与零初始化 Conv3d 加法注入（含自适应归一化与门控 α），经人类操作预训练（EgoDex 74M + VITRA 30.7M 帧）、54-DoF 真机后训练与因果 4 步 DMD 蒸馏，在单卡 H100 实现 40.0 FPS 实时流式合成数据以提升真机 π0.5 策略成功率（300 Real + 600 Teleop 均值 92.86%）。'
related:
- ./alibaba.md
- ./paper-rynnworld-4d-rgb-depth-flow.md
- ./paper-rynnworld-latent.md
- ./awesome-world-models.md
- ../overview/sun-awesome-wm-technology-map.md
- ../methods/generative-world-models.md
- ../methods/model-based-rl.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
sources:
- ../../sources/papers/sun_awesome_wm_2607_06558_rynnworld-teleop-an-action-conditioned-w.md
- ../../sources/papers/sun_awesome_wm_catalog.md
- ../../sources/repos/awesome-world-models.md
- ../../sources/repos/rynnworld-teleop.md
original: ../../sources/papers/sun_awesome_wm_2607_06558_rynnworld-teleop-an-action-conditioned-w.md
institutions:
- alibaba
project_id: rynnworld-teleop
authors:
  - "Haoyu Zhao"
  - "Xingyue Zhao"
  - "Hangyu Li"
  - "Biao Gong"
  - "Kehan Li"
  - "Siteng Huang"
  - "Xin Li"
  - "Deli Zhao"
  - "Zhongyu Li"
---

# RynnWorld-Teleop: An Action-Conditioned World Model for Digital Teleoperation

**RynnWorld-Teleop** 是香港中文大学、阿里巴巴达摩院与湖畔实验室联合推出的面向**数字遥操作（Digital Teleoperation）**的动作条件视频世界模型（arXiv:2607.06558v3，Apache-2.0 完整开源），将操作者实时手部姿态信号转化为虚拟机器人视角交互视频与配对动作轨迹，替代昂贵的真机遥操作硬件占用。

> 署名核对（2027-01-02）：[arXiv:2607.06558v3 作者元数据](https://arxiv.org/abs/2607.06558v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

在 `Wan2.2-TI2V-5B` 上引入**深度调制 2D 手部骨架控制视频 → 零初始化 Conv3d 逐体素加法注入 + 可学习缩放门控 α**，通过两阶段人类-真机渐进课程学习与跨块因果 4 步 DMD 流式蒸馏在单张 H100 上达到 **40.0 FPS** 生成吞吐，为真机策略低成本扩充高质量虚拟遥操作演示数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DoF | Degrees of Freedom | 自由度，本文平台为双臂 14-DoF + 双五指灵巧手 40-DoF（总 54-DoF） |
| DMD | Distribution Matching Distillation | 分布匹配蒸馏，将双向教师压缩为 4 步自回归流式生成学生 |
| KV Cache | Key-Value Cache | 自回归流式块间缓存（含跨块反向梯度）以维持长程一致 |
| VLA | Vision-Language-Action | 下游使用合成数据的视觉–语言–动作控制策略（本文验证 π0.5） |
| PSNR / FVD | Peak Signal-to-Noise Ratio / Fréchet Video Distance | 视频逐帧重建信噪比与整体分布保真指标 |

## 为什么重要

1. **直接切中 54-DoF 高自由度灵巧手遥操作“等真机 + 坏硬件”瓶颈：** 数字遥操作把“人在实验室排真机队采集数据”拆解为“少数真机数据适配世界模型 + 大量虚拟场景数字遥操作录制 + 策略混合微调”，大幅摊薄昂贵双臂+灵巧手硬件的边际成本。
2. **精确剖析教师→实时蒸馏的质量代价：** 论文不仅给出 40.0 FPS 极速数字，还诚实披露蒸馏后视频预测 PSNR（22.53 → 18.66）与 FVD（763 → 1534）的退化，以及“40 FPS 仅为世界模型 GPU 生成速度、不含姿态追踪与逆运动学延迟”，工程参考极高。
3. **验证合成遥操作对真机策略的量化增效：** 在 4 项双臂灵巧手真机任务（各 35 次闭环测试）上展示 300 条真机加 600 条数字遥操作即可将 `π0.5` 均值成功率从真机 77.14% 拉升到 **92.86%**。

## 核心原理与机制

### 1. 深度调制骨架表示与零初始化加法注入（§3）

- **控制信号统一投影：** 将人类或机器人的手腕与手指映射为 21 关键点 2D 骨架图，并用三维深度值调制骨骼着色/渲染强度（保留前后遮挡关系）。
- **低扰动通道注入：** 骨架控制视频经与 RGB 相同的 Wan 3D VAE 编码为潜空间特征 `z_c` 后，经零初始化 `control_patch_embedding`（Conv3d）映射到与视觉 patch 同维特征；采用**滑动均值/方差特征统计量对齐**并乘以可学习标量门控系数 `α` 直接逐点加至视觉块上，保持预训练初始态零破坏。

### 2. 三阶段人类→真机→因果实时蒸馏管线

- **Stage 0 & Stage 1（人类海量先验 + 骨架可控微调）：** 先在 **EgoDex（74M 帧）+ VITRA（30.7M 帧）** 海量第一视角人手操作视频上做无控制 SFT 与骨架条件微调，吸收物理抓握与手物因果交互先验。
- **Stage 2（目标机器人适配）：** 仅用 **1,800 条真实采集的双天机（TIANJI M6, 7-DoF×2）+ 灵巧手（WUJI, 20-DoF×2，共 54-DoF）** 轨迹进行条件微调，让世界模型将人手运动先验无缝迁移到目标机器人外观与机械限制。
- **Stage 3（双向教师→40 FPS 因果流式学生）：** 先经过因果流匹配单步速度回归预热（MSE warm-up），再采用含跨块 KV Cache 梯度的 4 步 **DMD** 对抗分布匹配蒸馏；配合 H100 FP8 量化与 `torch.compile`，最终单卡 H100 达到 **40.0 FPS**（480×832 流式输出）。

## 项目流程图

```mermaid
flowchart LR
  Pose["21 关键点深度调制手部骨架控制视频"] --> VAE["Wan2.2 3D VAE 潜编码"]
  Img["参考场景首帧 I_0 (+ 可选提示词)"] --> VAE
  VAE --> ZeroConv["control_patch_embedding (Conv3d 零初始化 + 统计对齐 * 门控 α)"]
  ZeroConv --> DiT["Wan2.2-TI2V-5B 骨干: Stage 0/1 人手视频 (104.7M 帧) → Stage 2 真机 1800 条 (54-DoF)"]
  DiT --> Distill["因果 MSE 预热 + 4 步 DMD 流式蒸馏 (跨块 KV Cache)"]
  Distill --> Rollout["数字遥操作合成轨迹 (40 FPS) → 联合真机训练 π0.5 策略"]
```

## 源码运行时序图

以下时序依据官方仓库 [`alibaba-damo-academy/RynnWorld-Teleop @ e0f4780`](https://github.com/alibaba-damo-academy/RynnWorld-Teleop) 实查关键文件绘制，涵盖训练入口 `finetune.py` / `core/streaming/train_distill.py` 与流式/用户推理入口 `inference_streaming.py` / `inference_user.py`：

```mermaid
sequenceDiagram
  participant User as "Operator / inference_streaming.py"
  participant Prep as "rynnworld_teleop_streaming_utils"
  participant Pipe as "WanStreamingPipeline / generate_streaming_block_v2"
  participant Model as "WanCausalTransformer3DModel"
  participant Cache as "DynamicCache (Sink + 滑动 KV Cache)"

  User->>Prep: read_image(first_frame) + read_control_video(control.mp4 -> 81 帧)
  Prep->>Prep: AutoencoderKLWan 分别编码首帧潜图与控制骨架潜视频
  User->>Model: load_teacher_into_pipe() + 可选 --fp8 (torchao) + --compile
  loop 逐块自回归生成 (block=3 流式)
    Pipe->>Model: 注入当前帧 control_patch_embedding * control_scale
    Model->>Cache: 读取 Sink frame + 滑动窗口历史 KV，输出 4 步 DMD 去噪隐状态
    Cache-->>Model: 写回当前块键值状态
    Pipe->>Prep: _decode_latent_to_uint8() 解码当前生成帧
  end
  Pipe-->>User: _write_mp4() 保存遥操作生成视频
```

## 评测与实验证据

### 1. 世界模型预测保真度与推理速度（arXiv:2607.06558v3）

- **实时吞吐：** Distilled Causal 学生模型经 FP8 + compile 在 **1×H100** 上达到 **40.0 FPS**（相对双向教师推理速度提升约 **125×**）；Robotic-Test 验证集上教师模型 PSNR 22.53 / FVD 763，4 步因果学生模型 PSNR 18.66 / FVD 1534。
- **跨本体消融：** 证明经 EgoDex + VITRA 人类预训练后再对真机微调，比跳过人类阶段直接在 1,800 条真机上训明显更快且动作跟踪误差更小。

### 2. 下游 `π0.5` 真机闭环成功率（4 任务 × 35 次试验）

| `π0.5` 策略训练集配置 | 平均真机闭环成功率 | 关键洞察 |
|---|---|---|
| 仅真机（300 Real） | 77.14% | 有限真机演示下的基线水平 |
| 仅数字遥操作合成（Pure Teleop） | >0（有限成功） | 存在视觉/动力学 sim-to-real 落差，独立替代真机尚不够 |
| 300 Real + 300 Teleop | 86.43% | 1:1 混入虚拟遥操作数据净涨 +9.29 个百分点 |
| **300 Real + 600 Teleop** | **92.86%** | 合成扩展比例增至 2 倍带来稳定额外提升（+15.72 pp） |

注：该系列工作随后被同团队扩展至 [RynnWorld-Latent](./paper-rynnworld-latent.md)，使用 RynnLAM 无标签潜在动作替换手工骨架实现更广的跨本体泛化，并在 Astribot-S1 移动底座平台对照 RynnWorld-Teleop 取得进一步增益。

## 与其他工作的对比

- **对比双向教师模型与无人类预训练基线**：Distilled Causal 学生模型经 FP8 + compile 在 1×H100 达到 **40.0 FPS**（相对双向教师推理提速约 **125×**），代价是 Robotic-Test 视觉保真度由教师的 PSNR 22.53 / FVD 763 降至 4 步学生模型的 18.66 / 1534；先经 EgoDex + VITRA 人类预训练再微调真机明显快于跳过人类阶段直接在 1,800 条真机上训练。
- **对比纯真机与纯合成训练基线**：4 项真机任务上，纯真机（300 Real）`π0.5` 平均成功率 **77.14%**，纯遥操作合成无法单独替代真机，而 `300 Real + 300 Teleop` 升至 **86.43%**、`300 Real + 600 Teleop` 升至 **92.86%**（+15.72 pp）；后续工作 [RynnWorld-Latent](./paper-rynnworld-latent.md) 以潜动作进一步扩展到移动底座等跨本体场景。

## 工程实践与开源状态

- **完整开源覆盖度（Apache-2.0）：**
  - GitHub 仓库 `alibaba-damo-academy/RynnWorld-Teleop @ e0f4780` 包含完整三段训练代码（`finetune.py` + `scripts/rynnworld_teleop_pretrain.sh`、`stage1_lora/sft`、`streaming_mse/dmd`）、非流式推理 `inference_user.py`、带 FP8/`torch.compile` 加速的流式推理 `inference_streaming.py`、控制视频生成 `generate_control_video.py` 以及 `example/` 下 8 个开箱即用演示样例（含预编码文本特征）。
  - Hugging Face 与 ModelScope 均已公开 `Alibaba-DAMO-Academy/RynnWorld-Teleop`（SFT，Apache-2.0）与 `Alibaba-DAMO-Academy/RynnWorld-Teleop-Causal`（流式因果版，Apache-2.0）。
- **依赖外部资产：** 须自行下载 `Wan-AI/Wan2.2-TI2V-5B-Diffusers` 底座权重；真机数据采集中用于采集天机+WUJI 手的手柄/手套追踪与下游 `π0.5` 策略训练代码不在本仓库中。

## 局限与风险

1. **只摊薄、不消除真机适配成本（Stage 2 仍必需）：** 论文明确指出新本体仍需一定量真机微调轨迹（本文约 1,800 条）来完成外观与几何对齐；纯合成数据无法直接实现高精度灵巧操作完全替代。
2. **40 FPS 不等同于整机在线端到端遥操作反馈延迟：** 40 FPS 仅指模型单帧 VAE+DiT 推理速率，真实数字遥操作还包含追踪设备（Vive/Manus Glove）采样、Pinocchio IK、Ruckig 平滑和显示传输耗时。
3. **仅靠背景或物体编辑合成的 OOD 图像未做策略实测：** 论文在策略提升章节使用的都是同环境重采的骨架轨迹，借助图像编辑器造 OOD 新场景对策略的泛化效果尚待实证检验。
4. **局限在静态视角双臂灵巧手：** 如 [RynnWorld-Latent](./paper-rynnworld-latent.md) 中对比实验所示，原始骨架驱动接口未原生覆盖轮式移动底盘（如 Astribot-S1）的大尺度底座视角位移。

## 结论

RynnWorld-Teleop 成功把“世界模型只做离线评测或长耗时渲染”推进到 **40 FPS 实时交互数字遥操作引擎**，提供了开源完整的 Wan2.2 因果流式蒸馏代码，并定量证实数字遥操作数据与真机混训能把高自由度双臂灵巧手 `π0.5` 成功率推至 92.86%。

- **硬件与场景匹配：** 已有至少千条级单形态真机底数、苦于无法大规模并发占用昂贵硬件采集多样化轨迹时，最适合用 Stage 1/2 做数字遥操作扩产。
- **蒸馏权衡评估：** 若用作高速在线策略过滤/人类试操作，启用 Causal DMD 版本（40 FPS）；若追求离线合成数据最高画质与极低幻觉，优先用双向教师 SFT 版本生成后再筛。
- **面向多移动平台扩展：** 涉及移动底座或无骨骼跨形态迁移时，推荐衔接后续 [RynnWorld-Latent](./paper-rynnworld-latent.md) 与 [RynnWorld-4D](./paper-rynnworld-4d-rgb-depth-flow.md)。

## 关联页面

- [阿里巴巴（Alibaba）](./alibaba.md) — 所属公司研发路线总览
- [RynnWorld-Latent](./paper-rynnworld-latent.md) — 从显式手骨进一步演进到 3D 连续潜动作接口的续作
- [RynnWorld-4D](./paper-rynnworld-4d-rgb-depth-flow.md) — 达摩院面向 4D 几何联合预测的同家族世界模型
- [Awesome World Models](./awesome-world-models.md) — 策展收录条目实体
- [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) — 812 Manipulation 分组入口
- [Generative World Models](../methods/generative-world-models.md) · [Model-Based RL](../methods/model-based-rl.md)
- [Manipulation](../tasks/manipulation.md) · [Locomotion](../tasks/locomotion.md)

## 参考来源

- [RynnWorld-Teleop 论文归档](../../sources/papers/sun_awesome_wm_2607_06558_rynnworld-teleop-an-action-conditioned-w.md) — `arXiv:2607.06558v3` 全文与实验表核对
- [RynnWorld-Teleop 源码归档](../../sources/repos/rynnworld-teleop.md) — `alibaba-damo-academy/RynnWorld-Teleop @ e0f4780` 源码与 HF 权重核查
- [Awesome World Models 总表](../../sources/papers/sun_awesome_wm_catalog.md) · [仓库归档](../../sources/repos/awesome-world-models.md)
- 官方入口：[arXiv:2607.06558](https://arxiv.org/abs/2607.06558) · [项目页](https://alibaba-damo-academy.github.io/RynnWorld-Teleop.github.io/) · [GitHub 仓库](https://github.com/alibaba-damo-academy/RynnWorld-Teleop) · [HF 模型](https://huggingface.co/Alibaba-DAMO-Academy/RynnWorld-Teleop)

## 推荐继续阅读

- [arXiv:2607.06558v3 原文 PDF](https://arxiv.org/pdf/2607.06558) — 查验深度骨架编码、DMD 跨块梯度传播与 4 任务实机消融详情
- [RynnWorld-Teleop Streaming 推理文档](https://github.com/alibaba-damo-academy/RynnWorld-Teleop#readme) — 运行 `inference_streaming.py` 体验 4 步因果流式生成

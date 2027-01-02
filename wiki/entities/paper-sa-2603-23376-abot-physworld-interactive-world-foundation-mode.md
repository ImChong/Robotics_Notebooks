---
type: entity
tags:
- paper
- world-model
- robotics
- manipulation
- dpo
- vace
- alibaba
- amap-cvlab
status: complete
updated: 2027-01-02
arxiv: '2603.23376'
venue: arXiv 2026
code: https://github.com/amap-cvlab/ABot-PhysWorld
summary: 'ABot-PhysWorld（arXiv:2603.23376v2，高德地图 AMAP CV Lab）基于 14B 参数 Wan2.1-I2V-14B Diffusion Transformer，结合约 300 万条四层均衡具身视频筛选与四阶段物理因果字幕、物理法则感知 Diffusion-DPO 对齐（Qwen3-VL-32B-Thinking 命题 + Gemini 3 Pro 锦标赛评分）与 VACE 并行上下文块动作条件注入，同步提出零样本物理评测集 EZSbench。'
related:
- ./alibaba.md
- ./paper-abot-m05-mobile-manipulation-wam.md
- ./paper-abot-world-05.md
- ./awesome-world-models.md
- ../overview/sun-awesome-wm-technology-map.md
- ../methods/generative-world-models.md
- ../methods/model-based-rl.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
sources:
- ../../sources/papers/sun_awesome_wm_2603_23376_abot-physworld-interactive-world-foundat.md
- ../../sources/papers/sun_awesome_wm_catalog.md
- ../../sources/repos/awesome-world-models.md
- ../../sources/repos/abot-physworld.md
original: ../../sources/papers/sun_awesome_wm_2603_23376_abot-physworld-interactive-world-foundat.md
institutions:
- alibaba
project_id: abot-physworld
authors:
  - "Yuzhi Chen"
  - "Ronghan Chen"
  - "Dongjie Huo"
  - "Yandan Yang"
  - "Dekang Qi"
  - "Haoyun Liu"
  - "Tong Lin"
  - "Shuang Zeng"
  - "Junjin Xiao"
  - "Xinyuan Chang"
  - "Feng Xiong"
  - "Xing Wei"
  - "Zhiheng Ma"
  - "Mu Xu"
---

# ABot-PhysWorld: Interactive World Foundation Model for Robotic Manipulation with Physics Alignment

**ABot-PhysWorld** 是阿里巴巴高德地图视觉实验室（AMAP CV Lab）推出的面向机器人操作、注重物理规律一致性与动作可控性的交互式世界基础模型（arXiv:2603.23376v2），并曾在 WorldArena 榜单获得第 1 名、CVPR 2026 GigaBrain Challenge World Model Track 获得第 2 名。

> 署名核对（2027-01-02）：[arXiv:2603.23376v2 作者元数据](https://arxiv.org/abs/2603.23376v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

在 14B 扩散变换器（`Wan2.1-I2V-14B-480P`）上依次完成约 300 万条跨本体操作数据的全参数 SFT、基于物理清单锦标赛偏好的 LoRA **Diffusion-DPO** 物理对齐，以及基于每 5 层克隆 **VACE** 并行上下文块的空间投影轨迹 **Action-to-Video (A2V)** 注入，同时构建零样本物理一致性基准 **EZSbench**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| DiT | Diffusion Transformer | 论文所用的 14B 视频生成扩散骨干架构（Wan2.1-I2V-14B） |
| DPO | Direct Preference Optimization | 直接偏好优化，用于用胜/负视频对对齐物理一致性 |
| VACE | Video All-in-One Creation and Editing | 用于在预训练 DiT 旁路注入空间动作特征的并行上下文块结构 |
| A2V | Action-to-Video | 由首帧、文本（可选）与机器人末端轨迹生成受控未来视频的任务路径 |
| EZSbench | Embodied-ZeroShot Benchmark | 论文发布的免训练重叠零样本具身物理一致性视频评测集 |

## 为什么重要

1. **正面拆解“画面好看但穿模反重力”的数据与对齐链路：** 通过“动力学运动过滤 + 四层层级均衡采样 + 四阶段结构化动作因果标注 + VLM 物理清单 DPO”完整工程闭环，证明物理常识需要显式偏好信号而不只靠增大 I2V 预训练规模。
2. **保护预训练物理先验的空间动作注入方式：** 选用与骨干隔离的 VACE 并行上下文块（`layer 0, 5, ..., 35`）接收投影后的 7D/14D 末端姿态图，只修改少层残差输入而不破坏 SFT+DPO 阶段学会的通用物理先验。
3. **提供解耦评审与负向提问的零样本物理评测模板：** EZSbench 刻意使用 Nano Banana + VLM 图像编辑造出训练外“未见本体+未见环境”首帧，并用 Qwen3-VL-32B-Thinking 命题 + Qwen2.5-VL-72B-Instruct 独立评分 + 30–50% 反向提问消除自评分偏差。

## 核心原理与机制

### 1. 约 300 万条数据清洗与四阶段因果标注（§2）

- **数据汇聚与滤波：** 整合 **AgiBot、RoboCoin、RoboMind、Galaxea、OXE** 共 5 大操作语料，经运动强度与平滑度过滤、语义过滤与动作轨迹一致性检验后，保留约 **300 万**条高质量 clips。
- **四层层级均衡：** 基于场景、对象、交互动词、相机视角与机器人的四级统计树均衡高频任务与稀缺数据集（如 RoboMind 保底采样下界）。
- **双阶段 VLM+LLM 标注：** 先由 `Qwen3-VL-32B` 抽取逐事件时序结构，再由 `Qwen3-32B-FP8` 重写为涵盖 *Scene Setup → Kinematics & Intent → Physical Contact → Post-Action Outcome* 四阶段的自然语言描述。

### 2. SFT → Diffusion-DPO → VACE A2V 三段式训练（§3）

1. **Stage 1 全参 SFT：** 在 128 张 NVIDIA H20 上以 DeepSpeed ZeRO-2 微调 `Wan2.1-I2V-14B-480P` 6,000 步（全局 batch 128，bf16，3 个视频特征分块并行缓存）。
2. **Stage 2 物理对齐 Diffusion-DPO：** 对每个测试提示生成 4 组候选轨迹视频，`Qwen3-VL-32B-Thinking` 动态生成针对接触、重力、不穿模与结构保持的检查清单，交由 **Gemini 3 Pro** 进行成对锦标赛打分构造 `(y_w, y_l)` 偏好对；在冻结参考模型上以 `LoRA rank=64`（`α=64`）微调扩散模型，使用速度匹配 MSE 改写的 DPO 损失直接抑制穿模与悬空伪影。
3. **Stage 3 VACE 动作条件控制（A2V）：** 将机械臂末端三维位姿与夹爪开合状态（单臂 7D / 双臂 14D）结合相机内外参投影到像素平面空间特征图，在 DiT 主干每第 5 层（第 `0, 5, ..., 35` 层）旁挂载可训练的 VACE 并行上下文块残差注入主干。

## 项目流程图

```mermaid
flowchart TB
  Raw["5 大操作语料 (AgiBot / RoboCoin / RoboMind / Galaxea / OXE)"] --> Filter["运动/语义过滤与四层树均衡采样 (~3M 片段)"]
  Filter --> Cap["Qwen3-VL-32B + Qwen3-32B-FP8 四阶段物理因果字幕"]
  Cap --> SFT["Stage 1: Wan2.1-I2V-14B 全参 SFT (128x H20, 6k 步)"]
  SFT --> Pair["候选生成 + Qwen3-VL-Thinking 检查表 + Gemini 3 Pro 成对优选"]
  Pair --> DPO["Stage 2: LoRA (r=64) 物理对齐 Diffusion-DPO"]
  DPO --> A2V["Stage 3: 7D/14D 空间投影轨迹图 + VACE 并行上下文块 (每 5 层注入)"]
  A2V --> Bench["PAI-Bench / EZSbench (双模型解耦评判) + A2V 轨迹一致性"]
```

## 源码运行时序图

以下时序依据官方仓库 [`amap-cvlab/ABot-PhysWorld @ 7d47080`](https://github.com/amap-cvlab/ABot-PhysWorld) 实查核心入口绘制，涵盖 I2V 主推理（`inference/inference.py`）、VACE 动作条件推理（`inference/inference_a2v.py`）与 zero-shot 评测（`EZS-Bench/evaluate_ezsbench.py`）：

```mermaid
sequenceDiagram
  participant CLI as "inference_a2v.py / inference.py"
  participant ActUtil as "diffsynth.utils.action_utils"
  participant Pipe as "WanVideoPipeline (wan_video_new_vace)"
  participant VACE as "VACE 并行上下文块 (层 0..35)"
  participant Eval as "EZS-Bench/evaluate_ezsbench.py"

  CLI->>CLI: 下载/加载 ModelScope amap_cvlab/Abot-PhysWorld (abotpw_i2v_480p.safetensors)
  CLI->>Pipe: 加载 Wan2.1-I2V-14B 底座 + SFT/DPO DiT 权重 + VACE 权重
  CLI->>ActUtil: load_actions_with_quat() + load_camera_params() 读取动作与相机参数
  ActUtil->>ActUtil: get_traj_maps() 生成空间轨迹条件张量
  CLI->>Pipe: 调用 WanVideoPipeline 采样 (默认 480x832/640, 81~121 帧, 50 步, cfg=5.0)
  Pipe->>VACE: 每 5 个 DiT block 残差注入动作空间上下文
  VACE-->>Pipe: 动作条件引导隐表征
  Pipe-->>CLI: save_video() 保存生成视频 (+ 可选动作轨迹叠加可视化)
  CLI->>Eval: (评测分支) torchrun evaluate_ezsbench.py 结合 Qwen2.5-VL-72B 评估质量与物理清单分
```

## 评测与实验证据

| 评测基准与指标 | 评估重点 | ABot-PhysWorld 结果 | 最强对照基线 |
|---|---|---|---|
| **PAI-Bench（Robot 子集，Table 1）** | 领域物理忠实度与总体质量 | **Domain 0.9306 / Avg 0.8491** | Wan2.5（0.8644） / Cosmos 等 |
| **EZSbench（Table 2，免训练重叠）** | 未见本体+场景+任务零样本泛化 | **Domain 0.8366 / Avg 0.8030** | WoW（Domain 0.7951） |
| **A2V 动作可控评估（Table 3）** | 给定 3D 动作的视觉响应精确度 | **PSNR 21.09 / Traj Consistency 0.8522** | Enerverse（0.8157） |

另注：官方团队后续在 [ABot-M0.5](./paper-abot-m05-mobile-manipulation-wam.md) 与 [ABot-World-0.5](./paper-abot-world-05.md) 中把世界预测继续对接至动作头与更高速流式（21–24 FPS）演化。

## 与其他工作的对比

- **对比通用视频与世界模型基线（Wan2.5 / Cosmos / WoW / Enerverse）**：在 PAI-Bench Robot 子集上取得 **Domain 0.9306 / Avg 0.8491**，高于 Wan2.5（0.8644）与 Cosmos 等基线；在免训练重叠的 EZSbench 上取得 **Domain 0.8366 / Avg 0.8030**，高于 WoW（Domain 0.7951）；在 A2V 动作可控评估中轨迹一致性达 **0.8522**（PSNR 21.09），高于 Enerverse（0.8157）。

## 工程实践与开源状态

- **已公开资产：**
  - **代码仓：** [`amap-cvlab/ABot-PhysWorld @ 7d47080`](https://github.com/amap-cvlab/ABot-PhysWorld) 开放 SFT（`training/run_train.sh`）、特征缓存训练、LoRA Diffusion-DPO（`training/run_preprocess_dpo.sh` & `run_train_dpo.sh`）、VACE A2V 训练（`training/run_train_a2v.sh`）以及完整 `EZS-Bench` 评估工具链。
  - **权重与数据：** HF `acvlab/ABot-PhysWorld` 与 ModelScope `amap_cvlab/Abot-PhysWorld` 托管主 I2V 权重 `abotpw_i2v_480p.safetensors`；ModelScope 同步发布 SFT 训练语料 `ABot-PhysWorld_SFT_Training_Data_v1` 与 `EZS-Bench_data`（评估工具首次运行需约 150 GB 自动拉取 `Qwen2.5-VL-72B-Instruct` 裁判模型）。
- **未补齐与工程注意事项：**
  - `inference/inference_a2v.py` 第 69–70 行对 `dit_checkpoint.safetensors` 与 `vace_checkpoint.safetensors` 仍标注 `# placeholder: update after uploading A2V DiT/VACE weights`，使用 A2V 推理通常需自训 VACE 或手动传入 `--dit_checkpoint_path` / `--vace_checkpoint_path`。
  - **硬件要求：** README 标明推理最低需 24 GB 显存（开启 Tiled VAE），无分块最佳性能推荐 >= 60 GB GPU；仓库根目录实查未放置 `LICENSE` 文件，使用前需确认 ModelScope/HF 模型页具体授权说明。

## 局限与风险

1. **停留在视觉世界预测与开环评估：** 全文评估物理一致性（PAI-Bench / EZSbench）和动作响应视觉指标（PSNR / 轨迹一致性），尚未将生成的未来视频或潜状态接入真实闭环机械臂控制策略。
2. **14B 扩散主干实时预算限制：** 默认配置需要 50 步采样与至少 24–60 GB VRAM 才能输出 81–121 帧视频，定位为离线数据增强/物理重现与高精度评估引擎，尚不符合机载高频闭环实时预算。
3. **自动 DPO 判别与裁判依赖大模型：** 偏好构造借助强闭源裁判（Gemini 3 Pro）且 EZSbench 全套评分需本地部署 72B VLM，存在较高评测算力门槛。

## 结论

ABot-PhysWorld 是高德 CV Lab 具身世界模型体系中面向物理真实性与零样本评测的重要基石：证明仅靠大规模视频训练无法自动解决穿透与浮空问题，必须靠结构化因果字幕、物理检查表引导的 DPO 对齐以及隔离旁路动作注入才能获得物理可控的视频生成先验。

- **何时引入 ABot-PhysWorld：** 需要高精度具身操作数据合成、跨视角/未见机器人反事实预演，或用 EZSbench 体检自有世界模型物理失真率时优先使用。
- **工程启动顺序：** 若仅验证图文 I2V 物理生成直接跑 `inference/inference.py`；若做 A2V 动作可控先确认 ModelScope A2V 权重是否更新或按 `training/run_train_a2v.sh` 自训 VACE 模块。
- **配套链路建议：** 需要真机闭环策略控制应转向同组 [ABot-M0.5](./paper-abot-m05-mobile-manipulation-wam.md)；需要实时流式可玩世界模型可参考同公司 [DreamX-World 1.0](./paper-sa-2606-16993-dreamx-world-1-0-a-general-purpose-interactive-w.md) 或达摩院 [RynnWorld-Teleop](./paper-sa-2607-06558-rynnworld-teleop-an-action-conditioned-world-mod.md)。

## 关联页面

- [阿里巴巴（Alibaba）](./alibaba.md) — 所属公司研发总览与高德 ABot 系列全景
- [ABot-M0.5](./paper-abot-m05-mobile-manipulation-wam.md) — 高德后续将世界预测与移动操作动作策略合一的工作
- [ABot-World-0.5](./paper-abot-world-05.md) — 高德后续 21–24 FPS 流式世界基础模型演进
- [Awesome World Models](./awesome-world-models.md) — 策展收录条目实体
- [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) — 42 Visual / Video World Models 分组总览
- [Generative World Models](../methods/generative-world-models.md) — 生成式世界模型方法枢纽
- [Model-Based RL](../methods/model-based-rl.md)
- [Manipulation](../tasks/manipulation.md) 与 [Locomotion](../tasks/locomotion.md)

## 参考来源

- [ABot-PhysWorld 论文归档](../../sources/papers/sun_awesome_wm_2603_23376_abot-physworld-interactive-world-foundat.md) — `arXiv:2603.23376v2` 全文核对
- [ABot-PhysWorld 源码归档](../../sources/repos/abot-physworld.md) — `amap-cvlab/ABot-PhysWorld @ 7d47080` 与权重状态核查
- [Awesome World Models 总表](../../sources/papers/sun_awesome_wm_catalog.md) · [仓库归档](../../sources/repos/awesome-world-models.md)
- 官方入口：[arXiv:2603.23376](https://arxiv.org/abs/2603.23376) · [GitHub 仓库](https://github.com/amap-cvlab/ABot-PhysWorld) · [Hugging Face 模型库](https://huggingface.co/acvlab/ABot-PhysWorld)

## 推荐继续阅读

- [arXiv:2603.23376v2 论文全文](https://arxiv.org/pdf/2603.23376) — 查验四阶段因果字幕模板、DPO 超参及 EZSbench 对比明细
- [EZS-Bench 使用说明](https://github.com/amap-cvlab/ABot-PhysWorld/blob/main/EZS-Bench/README.md) — 在本地复现零样本物理一致性评测流程

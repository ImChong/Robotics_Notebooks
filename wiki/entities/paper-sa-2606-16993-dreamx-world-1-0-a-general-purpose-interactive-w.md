---
type: entity
tags:
- paper
- world-model
- interactive-simulation
- video-generation
- reinforcement-learning
- alibaba
- amap
status: complete
updated: 2026-12-12
arxiv: '2606.16993'
venue: arXiv 2026
project: https://www.dreamx-world.com
code: https://github.com/AMAP-ML/DreamX-World
summary: 'DreamX-World 1.0（arXiv:2606.16993v2，阿里巴巴高德 DreamX 团队）基于 Wan2.2-TI2V 5B，融合空间下采样 E-PRoPE 相机编码、几何检索重访记忆、组合事件微调、Causal Forcing 长程稳定训练、DiffusionNFT RL 对齐与 INT8/FP8/剪枝 VAE 流式加速系统，在 8x RTX 5090 实现最高 16 FPS 交互式长程世界模拟。'
related:
- ./alibaba.md
- ./paper-dreamx-phi.md
- ./paper-wan-video.md
- ./awesome-world-models.md
- ../overview/sun-awesome-wm-technology-map.md
- ../methods/generative-world-models.md
- ../methods/model-based-rl.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
sources:
- ../../sources/papers/sun_awesome_wm_2606_16993_dreamx-world-1-0-a-general-purpose-inter.md
- ../../sources/repos/dreamx-world.md
- ../../sources/papers/sun_awesome_wm_catalog.md
- ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2606_16993_dreamx-world-1-0-a-general-purpose-inter.md
institutions:
- alibaba
project_id: dreamx-world-1-0
---

# DreamX-World 1.0: A General-Purpose Interactive World Model

**DreamX-World 1.0** 是阿里巴巴高德地图 DreamX 团队发布的通用交互式世界基础模型（arXiv:2606.16993v2，官网 <https://www.dreamx-world.com>，代码与 5B 推理权重开源），聚焦相机可控漫游、长期场景重访一致性、可组合事件响应与实时交互流式推理。

## 一句话定义

以 `Wan2.2-TI2V`（5B）为视频扩散基座，通过 **E-PRoPE** 高效相对投影相机编码、几何检索历史记忆机制、组合事件微调（Event Instruction Tuning）、**Causal Forcing + DiffusionNFT** 长程稳定训练与四步 I2V DMD 蒸馏，再配全套量化/剪枝 VAE/异步流水线实现最长分钟级与最高 16 FPS 的交互式世界模拟。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| E-PRoPE | Efficient Projective RoPE | 对 PRoPE 空间相机分支执行 >4.5 倍下采样的低耗时相机位置编码 |
| SVI | Stable Video Infinity (Error Recycling) | 论文引入用于降低长时程滚动色偏和崩溃误差累积的历史扰动回收策略 |
| DMD | Distribution Matching Distillation | 分布匹配蒸馏，将双向教师蒸馏为少步因果流式学生模型 |
| DiffusionNFT | Diffusion Negative-aware FineTuning | 前向过程中融合相机奖励与视频质量奖励的强化学习后训练机制 |
| ParaVAE | Parallel VAE | 将剪枝后的时空 VAE 与异步推理重叠执行以消除长解码卡顿 |

## 为什么重要

1. **填补通用可玩世界模型的相机+记忆+事件三合一架构：** 同期许多世界模型要么只能单向相机推进（重访即失忆），要么只能靠文生图被动演变；DreamX-World 把几何重访检索、单/多事件组合提示词与第一/第三人称相机控制打通在一个 5B 主干中。
2. **详尽给出交互式世界模型系统工程降耗时清单：** 从模型侧 **E-PRoPE（单条推理 80 s → 59 s）** 到推理侧 **INT8 SageAttention + FP8 AngelSlim + TeaCache + 剪枝 75% 通道的 Matrix-Game 3.0 VAE + ParaVAE 并行计算**，逐项测算如何从数百秒离线渲染压到 8×RTX 5090 的 16 FPS 交互体验。
3. **验证通用世界模型的“具身下游边界”：** 在同仓库/同生态对照工作（如 [HarnessEval-W](./paper-harnesseval-w.md) 等外部测评）与正文实验里清晰区分通用交互视觉/重访得分与机器人闭环动作执行之间的差异。

## 核心原理与机制

### 1. 数据引擎与四阶段渐进式训练路线（§2–§3）

- **多源相机标定与事件数据：** 混合 Unreal Engine 虚幻引擎合成轨迹、游戏实录画面（第一/第三人称）及真实世界视频，经统一 6-DoF 相机位姿估计与运动强度/视角一致性滤波构建训练集；并针对单事件与组合事件构建 Event Instruction Tuning 语料。
- **E-PRoPE 相机编码：** 针对传统 PRoPE 计算开销过大的问题，在 3D 位置与相机外参子矩阵投影前对空间通道进行 **>4.5× 下采样**，在保持精密空间几何对齐的同时将 5B 生成总延迟由 80 s 压降至 59 s。
- **基于几何覆盖率的记忆检索与 SVI 误差回收：** 在生成长序列时利用当前相机视锥与历史帧位姿/深度几何交并比检索相关性最高的历史关键帧作为条件记忆，有效修复折返重访时墙体/物件漂移或消失问题。
- **因果蒸馏与 RL 后训练：** 先用 **Causal Forcing** + **LongLive / Infinity-RoPE** 帧间注意力过渡与 I2V 分布匹配蒸馏（DMD）转成因果自回归学生模型，再用 **DiffusionNFT** 同时接入“相机位姿对齐度奖励 + 视觉质量奖励”修正长时偏移与模糊。

### 2. 16 FPS 流式加速系统（§4）

在 8×RTX 5090 上整合四层优化实现最高 **16 FPS** 流式交互：
- Attention 算子采用 **INT8 SageAttention** 量化，FFN 线性层经 **AngelSlim** 离线量化至 **FP8**；
- 引入 **TeaCache** 跳步复用跨扩散步特征残差；
- 将 VAE 解码替换为剪枝率 **75%** 的 **Matrix-Game 3.0 VAE** 并结合 **ParaVAE** 异步管线隐藏首尾解码阻塞。

## 项目流程图

```mermaid
flowchart LR
  Data["UE 合成 + 游戏实录 + 真实世界视频 (相机估计/严格过滤)"] --> Base["Wan2.2-TI2V 5B + E-PRoPE (空间下采样 >4.5x)"]
  Base --> Mem["几何视锥记忆检索 + SVI 误差回收 + Event 微调"]
  Mem --> Causal["Causal Forcing + LongLive/Infinity-RoPE + I2V DMD 蒸馏"]
  Causal --> RL["DiffusionNFT RL 对齐 (相机精准度奖励 + 画质奖励)"]
  RL --> Fast["实时推理加速栈 (INT8 SageAttn + FP8 FFN + TeaCache + 75% 剪枝 VAE + ParaVAE)"]
```

## 源码运行时序图

以下时序依据官方代码仓库 [`AMAP-ML/DreamX-World`](https://github.com/AMAP-ML/DreamX-World)（Apache-2.0，核对主推理入口 `inference_ar_forcing.py` 与 `pipeline/pipeline_causal_camera.py`、`inference_README.md`；注意 `AMAP-ML/DreamX_World` 为静态项目页仓库）梳理：

```mermaid
sequenceDiagram
  participant CLI as "inference_ar_forcing.py"
  participant Traj as "utils/trajectory_processor.py"
  participant Pipe as "CausalCameraInferencePipeline"
  participant Model as "causal_camera_model_2_2_prope_infinity"
  participant Mem as "utils/memory.py (DynamicSwap / VAE)"

  CLI->>CLI: 解析 --config_path causal_camera_forcing_5b.yaml 与 eval.json (键盘序列如 wj/s + speed)
  CLI->>Traj: generate_trajectory_from_json() + _invert_SE3() 生成相机 SE(3) 矩阵与 K 内参
  CLI->>Pipe: 加载 Wan2.2-TI2V-5B 底座及 GD-ML/DreamX-World-5B 因果权重
  CLI->>Mem: 通过 DynamicSwapInstaller 配置低显存或序列并行 (dist/wan_xfuser.py)
  loop 按 chunk 自回归递增帧数 (--num_output_frames)
    Pipe->>Model: 注入 PRoPE/E-PRoPE 相机张量并运行少步因果去噪
    Model-->>Pipe: 输出潜视频块并更新缓存
  end
  Pipe-->>CLI: postprocess_video_frames() + write_video() 导出 mp4
```

## 评测与实验证据

| 评测维度（arXiv:2606.16993v2） | DreamX-World 1.0 成绩 | 对比基线与说明 |
|---|---|---|
| **5s 短程综合评分（Table 3）** | **Overall 84.76**（Camera Control **73.75**） | 高于同测 HY-WorldPlay 1.5（Overall 80.79）与 LingBot-World（Overall 80.45） |
| **30s 长程自回归评测（Table 4）** | **Overall 70.41** | 长程一致性下保持较高画质与可控相机响应 |
| **10s 重访记忆一致性（Table 5）** | **PSNR +3.92 dB / DINO-Sim +0.246**（启用几何记忆 vs 无记忆） | 覆盖折返原路、闭环绕回及旋转平移三类重访轨迹 |
| **官方 README 单卡实测算力（1×H20 720p）** | 双向 5B-Cam 5s：**509 s / 38 GB**；自回归 5B 5s：**26 s / 40 GB**；5B 60s：**342 s / 72 GB** | 包含去噪 + VAE 解码总耗时 |

注：关于 8×RTX 5090 的 16 FPS 为论文流式完整优化配方下的吞吐；单卡开源脚本默认未经全套量化剪枝时 1×H20 5s 720p 耗时 26 s。

## 与其他工作的对比

- **对比交互式世界模型基线（HY-WorldPlay 1.5 / LingBot-World）**：在 5s 短程综合评分上取得 **Overall 84.76**（Camera Control **73.75**），高于同测的 HY-WorldPlay 1.5（80.79）与 LingBot-World（80.45）；同时扩展至 30s 长程自回归评测（Overall 70.41）。
- **对比无几何记忆的消融基线**：在 10s 重访记忆一致性测试中，启用几何记忆相对无记忆基线带来 **PSNR +3.92 dB / DINO-Sim +0.246** 的一致性提升。

## 工程实践与开源状态

- **代码仓与项目页区分：** 真实源码仓库为 **`AMAP-ML/DreamX-World`**（带连字符 `-`，Apache-2.0，791+ Stars）；GitHub 上的 `AMAP-ML/DreamX_World`（下划线 `_`）仅存放 `DreamX-World.github.io` 静态网页代码。
- **已公开模型与脚本：** Hugging Face（`GD-ML/DreamX-World-5B` 下载约 3,211 次、`GD-ML/DreamX-World-5B-Cam` 下载约 1,124 次，模型卡标 MIT）与 ModelScope 均已开放；代码包含 `inference_dreamx5b.py`（双向 5B-Cam）、`inference_ar_forcing.py`（长程 AR 5B）以及支持键盘动作符号映射表（`w/s/a/d/i/k/j/l` 与复合键位如 `wj`、`dj`）。
- **未开源部分与规划项：** 训练与 RL（Causal Forcing / DiffusionNFT / DMD）微调脚本、私有 Unreal 与游戏训练数据集尚未包含在公开代码中；README Plan 列表中的 `DreamX-World-14B-Cam` 与音视频联合生成模型尚处于未勾未发布状态。

## 局限与风险

1. **主要面向漫游交互与开放世界事件，不包含机器人实体动作空间：** 动作输入映射相机位移/俯仰偏航与文字事件描述，无法直接作为机械臂关节/末端控制策略（需下游策略或重定位桥梁，详见同团队后续视觉—动作模型线）。
2. **极速交互体验对硬件与专项引擎依赖高：** 16 FPS 实测建立在 8 张 RTX 5090 + INT8 SageAttention + FP8 + 75% 剪枝 VAE 协同运行之上，单卡开源脚本（1×H20 约 26 s/5s）尚属准离线批量渲染速度。
3. **重访记忆仍面临复杂遮挡或大视角突变漂移：** 几何检索依赖前序估计位姿质量；长时多次循环旋转在极少纹理场景下依然会受累计误差影响。

## 结论

DreamX-World 1.0 代表阿里巴巴高德系在“通用交互式世界基础模型”方向的技术标杆，将 E-PRoPE、几何记忆重访、组合事件与蒸馏+RL 推理优化系统打通；后续又在 [DreamX-Phi 1.0](./paper-dreamx-phi.md) 中向极低延迟交互演化。

- **开源复现建议：** 拉取 `AMAP-ML/DreamX-World` 并下载 Wan2.2-5B-TI2V 底座与 `GD-ML/DreamX-World-5B`（AR）权重即可体验长程相机生成（勿误入 `AMAP-ML/DreamX_World` 网页仓）。
- **硬件预算规划：** 单卡实验建议预留 >= 40–72 GB 显存跑 720p 自回归推理；追求秒级交互请直接在官方网页平台体验或复用仓库分布式/量化组件。
- **边界对齐：** 研究机器人抓放/物理接触仿真建议对接同实验室 [ABot-PhysWorld](./paper-sa-2603-23376-abot-physworld-interactive-world-foundation-mode.md) 与 [ABot-World-0.5](./paper-abot-world-05.md)。

## 关联页面

- [阿里巴巴（Alibaba）](./alibaba.md) — 所属公司研发总览
- [DreamX-Phi 1.0](./paper-dreamx-phi.md) — 高德后续低延迟交互世界模型演化
- [Wan（Wan2.1 / Wan2.2）](./paper-wan-video.md) — 底层开源视频基础模型骨干
- [Awesome World Models](./awesome-world-models.md) — 策展清单实体
- [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) — 47 General Foundation World Models 分组
- [Generative World Models](../methods/generative-world-models.md) · [Model-Based RL](../methods/model-based-rl.md)
- [Manipulation](../tasks/manipulation.md) · [Locomotion](../tasks/locomotion.md)

## 参考来源

- [DreamX-World 1.0 论文归档](../../sources/papers/sun_awesome_wm_2606_16993_dreamx-world-1-0-a-general-purpose-inter.md) — `arXiv:2606.16993v2` 全文核对
- [AMAP-ML/DreamX-World 仓库归档](../../sources/repos/dreamx-world.md) — `AMAP-ML/DreamX-World` Apache-2.0 代码与 HF 权重核查
- [Awesome World Models 总表](../../sources/papers/sun_awesome_wm_catalog.md) · [仓库归档](../../sources/repos/awesome-world-models.md)
- 官方入口：[arXiv:2606.16993](https://arxiv.org/abs/2606.16993) · [官网 DreamX-World](https://www.dreamx-world.com) · [GitHub 仓库](https://github.com/AMAP-ML/DreamX-World) · [HF 模型库](https://huggingface.co/GD-ML/DreamX-World-5B)

## 推荐继续阅读

- [arXiv:2606.16993v2 原文](https://arxiv.org/pdf/2606.16993) — 查验 E-PRoPE 空间下采样公式、DiffusionNFT 奖励设计与 16 FPS 加速消融
- [HarnessEval-W](./paper-harnesseval-w.md) — 在交互式世界模型基准中对比 DreamX-World 与 Wan2.2 / HY-WorldPlay 的能力得失

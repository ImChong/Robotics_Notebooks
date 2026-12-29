---
type: entity
project_id: robotdlss
arxiv: "2612.14021"
project: https://allenai.github.io/RobotDLSS/
code: https://github.com/allenai/RobotDLSS
weights: https://huggingface.co/allenai/RobotDLSS
tags: [paper, sim2real, rendering, visual-domain-adaptation, diffusion, ai2, stanford, nus]
status: complete
updated: 2026-12-29
summary: "RobotDLSS 用参考图像条件化单步扩散重渲染仿真 RGB，保持布局并改善真实外观；支持并行多视角和时序记忆，后续蒸馏 L/M/S 面向低延迟渲染。"
related:
  - ../methods/domain-adaptation-for-sim2real.md
  - ../methods/sim2real-transfer-workflow.md
  - ./paper-molmobot.md
  - ./paper-molmospaces-commonsense.md
  - ./paper-simplerenv-real2sim-eval.md
  - ./dataset-molmobot-data.md
  - ./robo-render.md
original:
  - ../../sources/papers/robotdlss-arxiv-2612-14021.md
sources:
  - ../../sources/papers/robotdlss-arxiv-2612-14021.md
  - ../../sources/sites/robotdlss.md
  - ../../sources/repos/robotdlss.md
---

# RobotDLSS：Sim-to-Real Rendering from Reference Images

[论文 v2](https://arxiv.org/abs/2612.14021v2) · [项目页](https://allenai.github.io/RobotDLSS/) · [推理代码](https://github.com/allenai/RobotDLSS) · [权重](https://huggingface.co/allenai/RobotDLSS) · [数据](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces)

## 一句话定义

用少量实际工作空间及物体照片作外观条件，把仿真相机 RGB 重渲染为与输入几何尽可能对齐的逼真图像；原仿真动作和状态轨迹继续用于策略学习，而非重新生成运动。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| DLSS | Deep Learning Super Sampling | 命名受游戏渲染启发，非 NVIDIA 产品 |
| G-buffer | Geometry Buffer | 深度、表面法线与实例图等几何条件 |
| AdaLN | Adaptive Layer Normalization | 按 token 注入外观特征 |
| LoRA | Low-Rank Adaptation | 低秩参数微调 |
| VAE | Variational Autoencoder | 图像与潜变量编解码 |
| PSNR | Peak Signal-to-Noise Ratio | 像素重建质量 |
| LPIPS | Learned Perceptual Image Patch Similarity | 感知距离，越低越好 |
| MMRV | Mean Maximum Rank Violation | 仿真对真机策略排名的违例代价 |

## 为什么重要

视觉 Sim2Real 不仅有材质、光照差异，还涉及对象外观与图像坐标的对应。普通生成式图像编辑或视频生成可能移动物体，令标签和动作不再匹配；传统域随机化则不保证数据与实际工作空间相似。RobotDLSS 将几何和外观分别交给仿真和参考条件，为离线合成数据和仿真闭环策略评估服务。

| 核心信息 | 内容 |
|---|---|
| 作者 | Xinyu Zhang、Tobias Jülg、Naman Shah、Max Argus、Jason Lee、Winson Han、Sumeet Batra、Rohun Tripathi、Jiafei Duan、Dieter Fox |
| 机构 | 艾伦人工智能研究所（AI2）、纽伦堡理工大学、斯坦福大学、新加坡国立大学 |
| 版本 | arXiv v2，2026-12-10 |
| 硬件 | 训练8×B200，论文评测单 H100；蒸馏另测 L40S |
| 开放 | 推理代码公开可读但许可 pending；权重与重渲染数据可访问，训练实现未公开 |

## 核心原理

1. **参考条件而非固定目标域**：源 RGB（可选 G-buffer、相机内外参）指定形状与姿态，参考整景和物体近照指定纹理、材质、光照。DINOv3-L/16 将输入编码为16×16 patches，经18层1024维16头 Transformer，在同相机、同时间多相机、参考图之间交替注意。参考射线投到源相机16个深度采样点，以深度几何引导相似度；实例编码进一步约束相同物体。缺少条件时相应分数禁用。
2. **一步渲染而非反复生成轨迹**：FLUX.2-klein 4B 的原始 transformer 和 VAE 冻结，rank64 LoRA + token-wise AdaLN 将 backbone 特征注入每 patch，B200训练；源图 VAE latent 与噪声拼接，单步生成后 VAE 解码。固定推理噪声；首帧和上一输出帧作为 anchor token，历史 KV 缓存。论文 backbone 约1.1B，head 训练参数176M。
3. **让网络学会读参考**：同一仿真几何用快速 raster 和高质量 Blender 成对渲染；真实图片先 SAM 2 分实例填色、MoGe-2法线与随机光做仿真化；目标和参考共同改色但源图不改，防止记忆外观。训练约47k场景、109M帧；等量采样真实/仿真而非原数据等量。先单帧训练（L1/LPIPS），再插入时序注意力，以自身历史输出做分段 self-rollout，加入时间差损失。

## 流程总览

```mermaid
flowchart TD
  S["仿真 RGB 和可选几何缓存"] --> B["DINOv3 参考条件 backbone"]
  R["工作空间和物体参考图"] --> B
  B --> A["视内、视间、参考注意力"]
  G["射线与实例对应"] --> A
  A --> F["FLUX.2 单步渲染头 / token-wise AdaLN"]
  S --> F
  H["首帧、前帧及已发布长期记忆"] --> F
  F --> V["VAE 解码与重渲染 RGB"]
  V --> H
  V --> P["离线策略训练或闭环视觉评测"]
  T["原仿真动作和状态"] --> P
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as CLI or caller
  participant C as clip.load_clip
  participant A as RobotDLSS API
  participant L as loader and inputs
  participant F as FastRenderer or DistilledStream
  participant O as Output files or sim
  U->>A: from_pretrained(variant, speed, revision)
  A->>L: resolve_model and load or distilled.load
  alt Full clip
    U->>A: render_clip
    A->>C: load_clip and refs.json
    C-->>A: Views and timestamps
    A->>L: build_batch and render
    L->>F: FastRenderer.render
    F->>F: stream_memory.stream and cached anchors
    F-->>A: per-camera frames
    A->>O: save_outputs and render_info.json
  else Distilled stream
    U->>A: open_stream then Stream.step
    A->>F: reset on first frame, step every frame
    F-->>A: RGB frame
    A-->>O: numpy or GPU tensor
  end
```

图对应公开提交的 CLI 与 API 主路径；full 的 reference 慢速分支存在未实现占位，不能把官方说明当已实测。蒸馏不含 full 的同时间跨相机联合注意力。

## 工程实践

### 运行与数据接口

- full：官方 `robotdlss check <clip>` 再 `robotdlss render <clip> --out <out> --speed balanced`，输入每相机 RGB、可选米制光轴深度、实例 ID、焦距/位姿和 refs.json。约17 GiB空闲显存（建议24GB），首次下载约13GB，上游权重另取。变体与版本固定后再复测。
- distilled：`RobotDLSS.from_pretrained(variant="distilled-l")`，`open_stream` 与 `Stream.step` 可返回 GPU tensor；每帧必须深度和 cam_to_world（OpenCV/OpenGL 约定），实例 ID 推荐。公开文档单相机一次一流；多相机串行或独立实例。
- 许可警示：根 LICENSE 仍为 pending，限定邀请协作者研究评估且不得再分发；公开仓库和非 gated 权重不等于可自由商用的开源。DINOv3 派生权重、FLUX.2 和数据底层资产许可分别确认。尚未进行模型推理；静态 AST 检查72个 Python 文件无语法错误。

## 实验评测与基线对比

### 量化渲染与速度

论文 v2 表2：159真实片段7894帧、175未见仿真场景480对891视角，静态/运动/多机器人 PSNR 22.03/15.46/17.76 dB，模拟28.25 dB。作者 H100 在448×256、batch1预热后14.5 FPS。不是物理闭环控制频率。A8 无参考时仿真 PSNR下降13.68 dB，错误场景参考下降17.04 dB；A7 去模拟配对数据实例绑定下降47.6pp。

官方后续蒸馏版在独立逐帧、512×512单相机协议（输入输出在 GPU、FP8/TensorRT fast、预热后）：

| 模型 | L40S FPS | H100 FPS | 静态 PSNR / LPIPS | 作者显存 |
|---|---:|---:|---|---:|
| Full | 3.2 | 6.9 | 20.09 / .182 | 约20 GiB |
| L | 44 | 62 | 19.72 / .191 | 约3 GiB |
| M | 69 | 89 | 19.52 / .197 | 约2.5 GiB |
| S | 131 | 160 | 19.12 / .221 | 约2 GiB |

L 逐帧更新前帧、M 每四帧更新、S 不读前帧；三者保留锚帧与长期记忆。小编码器/解码器和边缘引导上采样替代 full VAE，无需另下 FLUX.2。S 闪烁较多；细薄平面物体可能被渲染成背景。RTX3070 8GB 无法按 full 官方要求直接运行；蒸馏显存报告可作为选型线索，Ampere 无上述 FP8 加速，不能外推 FPS。

### 从仿真训练到真机

Franka FR3 + Robotiq 2F-85，堆叠/翻转/旋转每项1000轨迹，同动作、策略训练配置，只改变图像；DP 逐任务，π0.5 多任务。

| 数据图像 | DP 平均真机 | π0.5 平均真机 |
|---|---:|---:|
| Ray tracing | 17% | 36% |
| 加纹理随机化 | 44% | 65% |
| RobotDLSS | 61% | 80% |

三任务每策略每数据条件分别30/16/16次；π0.5 堆叠23/30 vs RT12/30，失败后的恢复9/15 vs1/14。作者统一本体感知映射、夹爪时序与控制匹配，非视觉照单全收。MolmoBot 30配对真机14/30→19/30，双侧精确 McNemar p≈0.180；样本仍不足以判定显著。其参考外观每 episode 由 FLUX.2 生成而非每帧任意生成，未见真机工作场景照片用于该数据的外观参考（机器人照片除外）。

### 从真机策略到仿真评估

SIMPLER 仅替换策略所见图像，9任务、37任务-策略对，各观察条件2184回合；RT-1、RT-1-X、Octo。人工视觉匹配 → RobotDLSS：偏差 −11.2→−3.4pp、MAE12.5→9.5pp、MMRV5.2→4.5pp、Pearson r0.74→0.82。仍有仿真排序误差及动力学其他因素，不能视作真实测试替代品。

### 公开数据的时间口径

[RobotDLSS-MolmoSpaces](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces) 521,555段（516,131 train、5,424 val），约1.267 TB，每段两套外观、外部及腕部两机位，原始 h5 状态与动作保留。实际448×256、7.5fps，被编码为624×352、15fps并重复奇数帧。基于 replay 过滤后轨迹清单加载；其余四路原传感器视频不在发布集内。不要将重复帧当作额外真实运动观测。

## 结论

参考条件重渲染将视觉域迁移转为可控生成，但不是新的运动策略或物理模型。

1. 先验证像素对齐、实例身份和相机坐标，再比较策略成功率。
2. 离线训练数据优先 full；闭环渲染从 distilled-L 起步，实测时延、抖动与重访一致性。
3. 评价视觉迁移时固定动作、数据、训练预算与本体控制条件。
4. 真实采样须按有效帧率处理；绝不把编码15fps当作7.5fps之外的新信息。
5. 按许可范围选择模型与数据，尤其检查非商业资产；缺失权限时不可声称可自由部署。

## 局限

- 参考图与源外观差距大时不一定服从；背景补全和细小文字可随长序列漂移，非数学保证的像素精确变换。
- 全模型渲染预算不适合大量在线并行 RL；蒸馏丢失多视角联合注意且依赖深度位姿。
- 真机结果作者报告，MolmoBot 改善尚不显著，机器人控制适配仍需另做。
- 代码许可未完成、训练环节没有发布；当前公开 full reference 分支是占位，未独立运行 GPU 评估。HF 数据与模型可访问但不表示许可无限制。

## 关联页面

- [Sim2Real 域适应](../methods/domain-adaptation-for-sim2real.md)
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)
- [MolmoBot](./paper-molmobot.md)
- [MolmoSpaces](./paper-molmospaces-commonsense.md)
- [SIMPLER](./paper-simplerenv-real2sim-eval.md)
- [MolmoBot 数据集](./dataset-molmobot-data.md)
- [RoboRender](./robo-render.md)
- [Sim2Real 纵深路线](../../roadmap/depth-sim2real.md)

## 参考来源

- [论文通读记录](../../sources/papers/robotdlss-arxiv-2612-14021.md)
- [官方项目与模型数据归档](../../sources/sites/robotdlss.md)
- [源码核查](../../sources/repos/robotdlss.md)

## 推荐继续阅读

- [论文附录](https://arxiv.org/pdf/2612.14021v2)
- [官方蒸馏文档](https://allenai.github.io/RobotDLSS/docs/distilled.md)
- [数据卡](https://huggingface.co/datasets/allenai/RobotDLSS-MolmoSpaces)

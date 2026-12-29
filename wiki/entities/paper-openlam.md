---
type: entity
project_id: openlam
project: "https://primotion-ai.github.io/OpenLAM/"
code: "https://github.com/primotion-ai/OpenLAM"
tags: [paper, latent-action, world-model, vla, wam, dexterous-manipulation]
status: complete
updated: 2026-12-29
summary: "OpenLAM 以大规模无动作标签帧对预训练共享潜动作表示，作为世界模型条件和机器人策略的额外运动监督。"
original:
  - ../../sources/papers/openlam-technical-report-20261228.md
sources:
  - ../../sources/papers/openlam-technical-report-20261228.md
  - ../../sources/repos/openlam.md
  - ../../sources/sites/openlam.md
  - ../../sources/models/openlam.md
related:
  - ../methods/robot-policy-learning.md
  - ../methods/generative-world-models.md
  - ./paper-openwam.md
---

# OpenLAM：世界建模与控制共享的潜动作基础模型

[技术报告](https://primotion-ai.github.io/OpenLAM/OpenLAM.pdf) · [项目](https://primotion-ai.github.io/OpenLAM/) · [代码](https://github.com/primotion-ai/OpenLAM) · [策略权重](https://huggingface.co/primotion-ai/OpenLAM)

## 一句话定义

从无动作标注的同视角两帧提取7个1024维潜动作槽，作为视频世界模型运动条件、WAM/VLA预测监督，而非直接输出机器人电机命令。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| LAM | Latent Action Model | 潜动作模型 |
| WAM | World Action Model | 世界动作模型 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| IDM | Inverse Dynamics Model | 逆动力学表征 |
| KL | Kullback-Leibler Divergence | 先验正则化 |
| FAAS | Functionally Aligned Action Space | 功能对齐动作空间 |

## 为什么重要

人类视频动作标签难以迁移到不同机器人关节；共同视觉变化作为辅助目标可共享信息，但相同像素变化也可能来自相机、环境或不同意图。

## 核心原理

1. 21,763h/72M帧对，以约0.4s间隔训练条件VAE。时空encoder输出7×1024后验，decoder用第一帧重建后一帧。RGB损失+KL .0002；模型1B至14B（含decoder），48 B200/50k步。主教师冻结后取posterior mean。
2. Wan2.2把16过渡的潜动作映射到28个条件token，生成目标场景的视频并加辅助运动loss；无未来目标帧。参考视频运动迁移仍需teacher标签，native命令预测不需要。
3. OpenWAM三流video、LA、robot action；32步三视角96 LA token，方向注意避免噪声动作污染LA；π0.5在已有action expert用视图特定7168→2048目标投影。联合流匹配预测原生动作与LA；部署仅执行原生动作，不需14B teacher。

## 流程总览

```mermaid
flowchart TD
 A["同视角相邻 RGB 帧"] --> E["时空编码器"]
 E --> Z["7 × 1024 潜动作"]
 Z --> D["重建未来帧并监督"]
 E --> F["冻结教师离线标注"]
 F --> WM["Wan 运动条件"]
 F --> W["WAM 和 VLA 辅助目标"]
 O["当前图像状态与任务"] --> W
 W --> X["联合预测潜动作与原生动作"]
 X --> R["仅原生动作进入控制接口"]
```

## 实验结果与基线对比

| 条件 | 作者报告 |
|---|---|
| 14B LARY | MSE .3186、Top1 66.60%，3B MSE .3131更好 |
| LIBERO / Plus | 99.4% / 71.0%（Plus OpenWAM-α69.2） |
| LIBERO-Pro / OOD | 23.6% vs22.9% / 20.5% vs15.8% |
| RoboTwin / VLABench | 70.1 vs69.0 / 61.3 vs58.9% |
| YAM/Piper 6个事后选定任务 | 65/120→94/120，即54.2→78.3% |
| Wuji四任务 | 40→60%（同时变化注意力mask） |
| DexJoCo-X七手六项 | 70.95→71.67%，三项退化 |
| H20 单chunk推理 | OpenWAM 683.51→919.23ms；π0.5 68.95→80.83ms |

首页图若将Plus 89.0%或OOD26.8%标为本方法，应以正文表12/13为准（分别是Qwen-RobotManip/π0.5）。真机六任务是事后选择不下降任务，含超参数选择，不能当无偏总体收益。MIND平移和成像改善但旋转误差1.580→2.205变差。

## 工程实践与代码执行时序

```mermaid
sequenceDiagram
 participant P as Current observation
 participant V as Policy
 participant E as Action expert
 participant H as Host controller
 P->>V: RGB,state,instruction
 V->>E: context + latent/action noise
 loop Joint denoising
 E->>E: motion-conditioned native prediction
 end
 E-->>V: native action chunk
 V-->>H: bounded reference window
 H-->>P: confirmed execution and fresh observation
```

原始策略输出YAM/Piper50×14、Wuji32×58；host负责安全验证和控制周期，GPU计时不含数据传输、解码或真实执行。YAM 40目标30Hz，Wuji16步后重规划；Piper接收器时间戳与可变ticks。源码支持离线回放，不提供完整经真机独立验收的通用控制器。公开28个策略目录索引与四仿真策略；未见14B教师或Wan adapter公开权重，详细许可未指定。三个人工合成试验评分断言通过，非控制实验。

## 局限与风险

生成视觉运动并不等于正确物理动作；teacher在训练标注时使用未来帧、部署不使用。6项真机有事后选择、训练计划与注意mask亦不同；1B/14B离线与闭环排序不一致。新增joint denoise耗时上升17.23–34.49%，需按硬件重新测量。完整数据未发布，权重/代码商用许可待说明。

## 结论

潜动作可作为额外监督共享视觉运动信息，仍需本体动作接口、闭环评测、独立任务选择和真实部署验收。

## 关联页面

- [机器人策略学习](../methods/robot-policy-learning.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [OpenWAM](paper-openwam.md)

## 参考来源

- [原报告](../../sources/papers/openlam-technical-report-20261228.md)
- [源代码核对](../../sources/repos/openlam.md)
- [项目](../../sources/sites/openlam.md)
- [权重目录](../../sources/models/openlam.md)

## 推荐继续阅读

- [技术报告附录 B、C：评测与推理时延协议](https://primotion-ai.github.io/OpenLAM/OpenLAM.pdf)

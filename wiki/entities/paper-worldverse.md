---
type: entity
project_id: worldverse
title: WorldVerse
arxiv: "2612.39578"
project: https://world-verse.github.io/
code: https://github.com/YuxueYang1204/WorldVerse
weights: https://huggingface.co/collections/Yuppie1204/worldverse
tags: [paper, world-models, 3dgs, video-generation, novel-view-synthesis, spatial-memory]
status: complete
updated: 2026-12-26
summary: "中科院自动化所与腾讯混元提出独立帧latent、RankRoPE相机位姿排序和3D统一渲染先验的世界模型；支持任意多视角联合生成及4步流式AR，静态场景重访一致性强，推理代码与权重已开放。"
original: ../../sources/papers/worldverse_arxiv_2612_39578.md
sources:
  - ../../sources/papers/worldverse_arxiv_2612_39578.md
  - ../../sources/repos/worldverse.md
  - ../../sources/sites/worldverse.md
related:
  - ./paper-lyra-2.md
  - ./paper-splatanything.md
  - ../methods/generative-world-models.md
  - ../methods/visual-3d-reconstruction.md
---

# WorldVerse：用相机位姿排序统一离散视角、连续轨迹和场景重访

## 一句话定义

给定一张或多张带相机参数的参考图及任意目标相机位姿，WorldVerse 利用视频扩散模型共同生成视图；可以选用外部重建的3D先验，或者只依靠相机信息，AR版则连续生成8帧动作无关的视觉块。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| RankRoPE | Rank-Based Rotary Positional Encoding | 根据相机几何排序而非视频下标旋转位置编码 |
| 3DGS | 3D Gaussian Splatting | 显式三维高斯渲染 |
| DiT | Diffusion Transformer | 扩散去噪Transformer |
| VAE | Variational Autoencoder | 图像/视频潜编码器 |
| AR | Autoregressive | 自回归 |
| PDD | Parallel Decoding Distillation | 多头并行区间速度蒸馏 |
| PDMD | Projected Distribution Matching Distillation | 投影分布匹配蒸馏 |
| CFG | Classifier-Free Guidance | 无分类器引导 |
| NVS | Novel View Synthesis | 新视角合成 |

## 为什么重要

传统顺序视频模型把A→B→C→A的两次A编码为相隔3帧，且稀疏相机之间可能无必要生成许多过渡帧。离散视图模型虽灵活却可能损失连续性。WorldVerse旨在用几何组织视角而不用时间排序；它是用于视觉观测合成的世界模型，不是基于关节动作的机器人动力学或策略。

## 核心原理

```mermaid
flowchart TD
    A["参考 RGB 与已知或外部估计相机"] --> B["独立帧 VAE"]
    A --> G["外部点云或 3DGS"]
    T["任意目标相机位姿和内参"] --> R["六轴位姿排序 RankRoPE"]
    A --> R
    G --> C["RGB、深度、覆盖率、可选掩码"]
    T --> C
    A --> P["Plücker 射线"]
    T --> P
    B --> D["洁净参考与噪声目标联合注意力"]
    R --> D
    P --> D
    C --> E["轻量控制分支"]
    E --> D
    D --> O["联合去噪与帧级 VAE 解码"]
    O --> V["指定视角 RGB 序列"]
```

1. 帧级VAE不做时间压缩，一视图一latent；参考保持σ=0，目标从噪声做flow matching。双向注意力让目标既看全部参考又彼此协调。
2. 以第一目标位姿为锚，归一化位置和单位前向向量拼成6D；将参考与目标六个分量分别排序，以锚rank为零。同一视角重访得到相同rank，而相邻视角有离散、相对可区分的相位。22对时间旋转维循环分配4/2/4/4/4/4，控制分支12对均分；空间RoPE和频率谱保留。rank是相对序，不是米制位姿距离，绕视轴的roll信息也不能由前向向量单独表达，仍需完整Plücker射线。
3. 点云按深度/焦距变成等方高斯，3DGS直接渲染目标RGB/深度/opacity；控制分支20块将残差注入主干前20层，仅目标token。所有参考和目标的Q/K还接收6D射线。训练40%不提供渲染，避免缺失处过度依赖错误3D；mask只是提示，生成内容不是实测。
4. Wan2.1-I2V-14B 名称不等于实际参数：DiT为16.40B，添加射线0.31B、控制0.53B得17.24B；RankRoPE 0新增参数，AR头加0.04B。64 H20训练两个10k阶段，中间前1000步余弦切rank；AR微调5k、PDD2k、PDMD200（4fake:1student）。
5. AR：8帧一块，以Reference、首块Sink、前块Tail为干净前缀，当前Target四步去噪。PDD蒸馏每区间的平均速度，PDMD用双向真实/假分数网络改善全序列并回放exit步骤，训练随机退出期望2.5 NFE/块；部署依然4步。双向先生成全局anchor视图，经参考包传给AR，缓解远端重访漂移。

```mermaid
flowchart LR
    R["参考帧和预生成全局 Anchor"] --> K["每窗口重算 RankRoPE 与干净 KV"]
    S["首块 Sink"] --> K
    T["最近块 Tail"] --> K
    C["下一块目标相机"] --> N["噪声 Target"]
    K --> D["4 次去噪"]
    N --> D
    D --> V["8 帧输出"]
    V --> T
```

## 工程实践

| 输入/输出 | 实际公开接口 |
|---|---|
| 图像 | reference目录，文件名字典序，meta指定first_frame |
| 相机 | cameras.npz，参考/目标各pose [R/F,4,4]、K [R/F,3,3] float32，OpenCV c2w |
| 约束 | target0 pose与K须匹配first_frame；米制divisor5，任意尺度取参考相机P90 |
| 可选渲染 | geometry.spz 或 rendering.npy [F,H,W,5]；RGB、camera-Z、alpha |
| 可选掩码 | [F,H,W,1] uint8；不保证复制像素 |
| 输出 | prediction.mp4，run_info.json；可PNG帧及对照视频 |
| 推理 | WorldVerse 35步CFG5，WorldVerse-AR 4步CFG1、默认8帧/batch |

公开推理源码已核对 `scene_package.py`、`camera_rope.py`、`camera_plucker.py` 与AR history、gsplat渲染。默认FP8/SageAttention/LightVAE Lite需匹配CUDA，单卡脚本默认CPU offload，专用low-VRAM尚未发布。各模型权重包约83.4/83.6GB并有7个denoiser分片；示例集约438MB，不是训练集。8卡双向SP4×2，AR SP8；SP分布token，各卡仍需模型副本。先做 `--check-only` 预检，验证相机、尺寸、权重头与格式，不等于GPU推理。本地通过原始相机函数五项CPU断言及八文件AST，未运行大模型。

## 评测与结果

| 评测 | 作者报告 | 限定条件 |
|---|---|---|
| Orbia v1.1 | 总分77.41，开放组第一、全组第二；control91.71 | 720例、单图+SplatAnything，Atlas81.19更高 |
| WorldExam重访 | return1.000、PSNR26.69、SSIM0.819、LPIPS0.086、94.88分 | 仅Scene Revisit，非机器人物理导航 |
| 6视图NVS | DL3DV双向18.52dB；Mip-NeRF360 17.04dB | 15/9场景、480×480；AR在Mip LPIPS .445优于双向 .472 |
| 顺序/打乱目标 | 18.77/18.82dB，flow warp均0.019 | 还原轨迹顺序后评估，非严格位级同输出 |
| 3/6/9参考3DGS增强 | DL3DV 16.35/18.18/19.59dB | 单独修复协议、832×480，不与方形NVS混用 |
| 先验消融 | 仅相机17.14dB、COLMAP18.32、VGGT-Ω18.34、SplatAnything18.49 | 6参考DL3DV；目标GT相机、估计参考位姿对齐GT |
| AR速度 | 1 H20 231.4s / 8 H20 35.3s | 80帧、6参考、832×480、4步，约0.35/2.27fps |

Oracle mask由GT与渲染一致性构造，18.34→20.94dB并非真实可用的免费提升。RankRoPE消融在PSNR/LPIPS领先，但Native RoPE两个flow误差更低；4步PDMD相对PDD改善LPIPS .382→.371而PSNR17.61→17.38，感知与重建误差需分开解释。720P anchor演示1203/720帧三圈、150目标单次双向生成是定性展示。

## 对比与选型

| 方案 | 适用边界 |
|---|---|
| WorldVerse双向 | 任意目标位置一次联合生成，非实时，耗费更多latent |
| WorldVerse-AR | 按连续路径返回RGB块，预生成anchors帮助重访，不持有全部历史 |
| Lyra 2.0 | 生成可探索视图后可重建显式Gaussian场景；关注资产导出 |
| SplatAnything | 前馈重建3DGS，提供WorldVerse几何先验，非同一任务 |

## 结论

最有价值的是以目标相机几何组织视频潜变量，把任意视图、连续轨迹以及显式几何补全统一在一个架构内。工程上可用于合成训练视角、补观测与视觉仿真候选，但真实机器人碰撞、接触和度量地图应由独立可校验物理/几何系统承担。

## 局限与风险

- 静态3D场景，不建模物体动力学、力、碰撞、接触或机器人动作反馈；冻结时刻bullet-time不等同4D动力学。
- 生成的遮挡外内容可能只是视觉合理、不是可测场景；严重位姿误差会破坏对齐，rank离散分组依赖当前视图集合。全景版8步采样与AR4步不同，代码提供透视输入格式，不把全景训练/交互WebUI视为公开完整功能。
- 论文速度远低于真实50Hz控制，导出fps不等于推理速度；RTX3070 8GB不能直接据此保证运行；低显存版本仍待办。
- 作者结果无独立GPU/真机复现；完整训练代码/数据未公开。掩码及几何先验有误仍会影响生成。

## 关联页面

- [Lyra 2.0](./paper-lyra-2.md)
- [SplatAnything](./paper-splatanything.md)
- [生成式世界模型](../methods/generative-world-models.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md)

## 参考来源

- [论文 v1 与补充](../../sources/papers/worldverse_arxiv_2612_39578.md)
- [开源代码、接口及权重核对](../../sources/repos/worldverse.md)
- [官方项目页](../../sources/sites/worldverse.md)

## 推荐继续阅读

- [生成式世界模型](../methods/generative-world-models.md)：观察合成与动作条件动力学的边界。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：如何将真实相机与外部几何估计用于生成。

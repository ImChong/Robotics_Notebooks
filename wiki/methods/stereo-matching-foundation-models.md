---
type: method
tags: [stereo-matching, depth-estimation, computer-vision, foundation-model, robotics-perception, benchmark]
status: complete
updated: 2026-12-24
original:
  - ../../sources/papers/nbs_arxiv_2608_28933.md
  - ../../sources/repos/nvlabs_foundation_stereo.md
  - ../../sources/repos/s2m2.md
related:
  - ../entities/paper-stereovit.md
  - ../entities/paper-nbs-no-bias-stereo.md
  - ../entities/paper-dinov2.md
  - ../entities/paper-dpt.md
  - ../entities/eth3d-stereo-benchmark.md
  - ../entities/middlebury-stereo-benchmark.md
  - ../entities/kitti-stereo-benchmark.md
  - ../concepts/state-estimation.md
  - ../entities/nvidia-nurec.md
  - ../queries/robot-perception-stack-selection-loop.md
sources:
  - ../../sources/papers/nbs_arxiv_2608_28933.md
  - ../../sources/papers/stereo_matching_ecosystem_bibliography.md
  - ../../sources/repos/nvlabs_foundation_stereo.md
  - ../../sources/repos/s2m2.md
summary: "立体匹配基础模型与经典基线选型轴：NBS 纯 ViT 无偏置路线对照 FoundationStereo、S²M²、Selective-IGEV、IGEV、CroCo、CREStereo、RAFT-Stereo；评测常看 ETH3D two-view、Middlebury V3、KITTI 2012/2015。"
---

# 立体匹配基础模型与基准生态

本页汇总 **双目立体匹配（stereo matching）** 在 **基础模型时代** 的主线方法与评测基准，以 [NBS](../entities/paper-nbs-no-bias-stereo.md)（*No Bias Stereo*，Intrinsic × Texas A&M，arXiv:2608.28933）为 **「纯 ViT、无相关体」** 范式锚点，串联机器人感知栈中常见的 **FoundationStereo**、**S²M²** 及经典 **IGEV / CREStereo / RAFT-Stereo** 对照。单目法线侧，[Poppy](../entities/paper-sa-2603-27891-poppy-polarization-normal-estimation.md) 用测试时偏振引导细化冻结 RGB 骨干的法线估计（ECCV 2026 Oral；已开源）。

## 一句话定义

**从校正双目图像估计稠密视差/深度：传统方法靠相关体与迭代 refinement；2024–2026 基础模型路线用大规模数据 + 强骨干（DINOv2/CroCo）换零样本与可扩展性；NBS 进一步主张连相关体都可省略。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Stereo | Stereo Matching | 双目立体匹配；视差 → 深度 |
| ZS | Zero-Shot | 零样本泛化到新场景（FoundationStereo 卖点） |
| GEV | Geometry Encoding Volume | IGEV 系迭代几何编码体 |
| STA | Side-Tuning Adapter | FoundationStereo 将冻结 DepthAnythingV2 特征适配到立体分支的旁路结构 |
| AHCF | Attentive Hybrid Cost Filtering | FoundationStereo 3D 轴平面卷积 APC 与视差 Transformer（DT）混合滤波 |
| MRT | Multi-Resolution Transformer | S²M² 多分辨率 Transformer（高分辨 1D 水平注意力 + 最粗尺度 2D 注意力） |
| EPE | End-Point Error | 视差端点误差 |
| D1 | Disparity Error > 3px | KITTI 常用坏点率 |
| ViT | Vision Transformer | NBS / DINOv2 骨干 |

## 为什么重要

- **机器人通用深度前端：** 头载/固定双目、RealSense 类传感器、仿真到真机的 **metric depth** 都依赖立体或立体+学习混合栈。
- **Real2Sim / 重建上游：** [NVIDIA NuRec](../entities/nvidia-nurec.md)、OSMO、Agentic Real2Sim 等管线常链 **FoundationStereo**；人形 [LadderMan](../entities/paper-ladderman-humanoid-perceptive-ladder-climbing.md) 用 **Fast-FoundationStereo** 作 VFM 深度。
- **范式正在切换：** NBS 证明 **无 correlation volume** 也可 SOTA — 选型时需区分 **已开源可部署** vs **论文 SOTA 待发布**。

## 主要技术路线

| 路线 | 代表 | 核心机制 | 开源 |
|------|------|----------|------|
| **循环相关场** | RAFT-Stereo, CREStereo | 多级/级联 correlation + GRU 更新 | 是 |
| **几何编码体** | IGEV, Selective-IGEV | 迭代 geometry encoding volume + 频域选择 | 是 |
| **预训练 + 微调** | CroCo v2 | 跨视图 completion 预训练 → 立体头 | 是 |
| **零样本基础模型** | FoundationStereo | 大规模预训练 → 零样本泛化 | 是 |
| **可扩展 FM** | S²M² | 可靠深度 + 可扩展训练 | 是 |
| **无偏置 ViT** | NBS | DINOv2-L + 交替 attention + DPT；**无** correlation volume | **待发布** |
| **会聚主动双目** | CBS | Gabor + 粗到细；水平/垂直视差；**非平行几何** | **已开源**（Zenodo） |

## 方法谱系（详表）

| 方法 | 会议/年 | 归纳偏置 | 代码 | 机器人相关印象 |
|------|---------|----------|------|----------------|
| [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) | 3DV 2021 | 多级循环相关场 | **已开源** | 经典强基线；[EGO-OSCAR](../entities/paper-ego-oscar.md) 曾测 |
| [CREStereo](https://github.com/megvii-research/CREStereo) | CVPR 2022 Oral | 级联循环 + 自适应相关 | **已开源** | 轻量（9.5M）；NBS 对照 |
| [CroCo](https://github.com/naver/croco) / [v2](https://arxiv.org/abs/2303.12017) | NeurIPS'22 / ICCV'23 | 跨视图 completion 预训练 | **已开源** | 立体/光流统一预训练 |
| [IGEV-Stereo](https://github.com/gangweix/IGEV) | CVPR 2023 | 迭代 geometry encoding volume | **已开源** | Selective-IGEV 上游 |
| [Selective-IGEV](https://github.com/Windsrain/Selective-Stereo/tree/main/Selective-IGEV) | arXiv 2024 | 自适应频域选择 + IGEV | **已开源** | NBS 交互对比对象 |
| [FoundationStereo](https://github.com/NVlabs/FoundationStereo) | CVPR 2025 | 零样本基础模型 | **已开源** | **机器人栈最常用** 开源立体 FM |
| [S²M²](https://github.com/junhong-3dv/s2m2) | ICCV 2025 | 可扩展可靠深度 | **已开源** | Middlebury/ETH3D 常报榜 |
| [NBS](../entities/paper-nbs-no-bias-stereo.md) | arXiv 2026 | **无相关体纯 ViT** | **未开源** | ETH3D/SimpleProc SOTA + 最高效率 |
| [CBS](../entities/paper-convergent-binocular-stereo.md) | Sci. Robot. 2026 | **会聚几何** Gabor 粗到细 | **已开源**（[Zenodo](https://doi.org/10.5281/zenodo.21053380)） | **主动人形头**；CBS-BM 基准；非 parallel 替代 |

### 骨干与头（NBS 栈）

| 组件 | 链接 | 本库页面 |
|------|------|----------|
| **DINOv2** | [github.com/facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | [paper-dinov2](../entities/paper-dinov2.md) |
| **DPT** | [github.com/isl-org/DPT](https://github.com/isl-org/DPT) | [paper-dpt](../entities/paper-dpt.md) |

## 核心原理

校正双目立体匹配的通用接口是输入一对已完成极线校正（rectified）的左右图像 $(I_l, I_r)$，输出左图坐标系下的稠密像素视差图 $d(u,v)$，并由针孔相机焦距 $f_x$ 与基线 $B$ 换算度量深度 $Z = f_x B / d$。基础模型时代的三条主线在「如何引入单目语义先验」与「如何降低全局匹配的分辨率瓶颈」上走出了不同机制：

1. **FoundationStereo（旁路单目适配 + 混合代价体滤波）：**
   - **STA 旁路融合：** 冻结互联网尺度单目基础模型 DepthAnythingV2，提取其 DPT 输出头前的高分辨率潜在特征，经 `4×4` stride-4 下采样后在 1/4 尺度与轻量 CNN（EdgeNeXt-S）金字塔拼接；相比直接换用骨干或全网解冻，既保留单目几何先验（解决弱纹理/反光/遮挡歧义）又保住高频局部匹配细节。
   - **AHCF 混合滤波 + 迭代细化：** 在 1/4 尺度构建组相关（`G=8`）与投影拼接混合的 4D 代价体，并用 **3D 轴平面卷积（APC，拆分为空间 $3\times3\times1$ 与视差 $1\times1\times17$）** 结合 **4 层 FlashAttention 视差 Transformer（DT）** 聚合长程视差上下文，随后经 3 级 `SelectiveConvGRU`（默认 32 次迭代）与凸组合上采样输出全分辨率视差。
   - **数据自策展：** 在 NVIDIA Omniverse 路径追踪渲染 **100 万（1M）** 合成双目对（FSD）上训练，并执行 2 轮「训练 → 筛选 BP-2 > 60% 歧义样本 → 重新生成」自策展。

2. **S²M²（多分辨率 1D/2D 注意力 + 最优传输联合估计）：**
   - **MRT + AGFL 特征金字塔：** 在 `{1/4, 1/8, 1/16, 1/32}` 四尺度并行运行 Multi-Resolution Transformer——高分辨率层仅沿水平极线做 1D 注意力以压低算力，仅最粗 `F32` 层做全 2D 自注意力；各尺度间通过自适应门控融合层（AGFL）交换全局上下文。
   - **Sinkhorn 最优传输 + 联合输出：** 在 1/4 尺度计算全对相关性后，用带 dustbin 的熵正则最优传输（OT）求解双向软一对一匹配计划，直接联合边缘化得到初始 **视差、遮挡（occlusion）与置信度（confidence）**；训练时加 **PMC（Probabilistic Mode Concentration）损失**，将匹配概率质量收敛到有效视差邻域内，因此只需全局置信度传播 + **3 步** 轻量局部细化（公开推理版将动态注意力细化替换为 UNet 以稳健导出 ONNX）。

3. **NBS（纯 ViT 无偏置端到端）：**
   - **去掉显式代价体与 GRU：** 将校正双目直接 patchify 为联合 token 序列送入 DINOv2（with registers）初始化的 **ViT-Large**：第 1–7 层做局部 self-attention 提取邻域特征，第 8–24 层每隔一层做全局 self-attention，由同一套注意力动态权衡跨图几何匹配与单目语义补全（即使右图全零置黑仍能输出合理相对深度）。
   - **高分辨率位置编码与归一化输出：** 亚像素精度高度依赖精细位置编码，NBS 将 DINOv2 原生 `37×37` 网格上采样至 `148×148`（966×546）及 `296×296`（1932×1330）；DPT 头预测 `[0, 1]` 归一化视差再乘图像宽度，配合 **2.4M 内部合成 + 13 公共集**（多阶段升分辨率至 1932×1330）与 masked L1 + 多尺度梯度匹配损失 $\mathcal{L}_{gm}$，在 SimpleProc-S 966×546 FP16 下跑到 **0.060 s / 1.23 GB**。

## 评测基准

| 基准 | 场景 | 常用指标 | 本库 |
|------|------|----------|------|
| [ETH3D Two-View](https://www.eth3d.net/low_res_two_view.php) | 高分辨率室内外 | EPE, bad@1/4 | [eth3d-stereo-benchmark](../entities/eth3d-stereo-benchmark.md) |
| [Middlebury V3](https://vision.middlebury.edu/stereo/eval3/) | 经典实验室场景 | bad %, avg err | [middlebury-stereo-benchmark](../entities/middlebury-stereo-benchmark.md) |
| [KITTI 2012/2015](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo) | 自动驾驶驾驶 | D1-all, EPE | [kitti-stereo-benchmark](../entities/kitti-stereo-benchmark.md) |
| **CBS-BM** | 会聚主动双目（自然图像） | 水平视差/深度误差 vs parallel | [paper-convergent-binocular-stereo](../entities/paper-convergent-binocular-stereo.md) |

**读榜提示：** NBS 主表强调 **ETH3D + SimpleProc（程序生成 OOD）+ XYZ-IBD（工业）**；Middlebury / KITTI 需查各论文原文是否提交。

## 流程总览（机器人栈典型位置）

```mermaid
flowchart LR
  subgraph sense [感知]
    CAM[校正双目 RGB]
  end
  subgraph stereo [立体前端 选型]
    FS[FoundationStereo\n已开源 ZS]
    NBS[NBS\n纯 ViT SOTA 待代码]
    LEG[CREStereo / IGEV\n轻量经典]
    CBS[CBS\n会聚主动双目]
  end
  subgraph down [下游]
    SLAM[SLAM / VIO]
    R2S[Real2Sim / NuRec]
    MANIP[抓取 / 避障]
  end
  CAM --> FS
  CAM --> NBS
  CAM --> LEG
  CAM --> CBS
  FS --> SLAM
  CBS --> MANIP
  FS --> R2S
  FS --> MANIP
```

## 源码运行时序图

以 FoundationStereo 为例（本页唯一已开源且有官方推理入口的主体），官方推理入口命令：`python scripts/run_demo.py --left_file ./assets/left.png --right_file ./assets/right.png --ckpt_dir ./pretrained_models/23-51-11/model_best_bp2.pth --out_dir ./test_outputs/`。

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户命令行
  participant D as scripts/run_demo.py
  participant M as core/foundation_stereo.py FoundationStereo
  participant F as core/extractor.py Feature 与 ContextNetDino
  participant G as core/geometry.py Combined_Geo_Encoding_Volume
  participant UP as core/update.py 更新块
  participant O as out_dir 输出
  U->>D: 传入左右图 ckpt_dir valid_iters scale
  D->>D: 读取 ckpt 同目录 cfg.yaml 并与命令行参数合并
  D->>M: 构造 FoundationStereo 并 load_state_dict 后 cuda eval
  D->>D: imageio 读左右图 按 scale 缩放 InputPadder 补齐到 32 的倍数
  D->>M: forward(img0, img1, iters, test_mode=True)
  M->>F: 左右图拼批 提取多尺度特征与 ViT 特征
  M->>M: 构建 gwc 体与 concat 体 经 corr_stem 与 hourglass 代价聚合
  M->>M: classifier 加 softmax 与 disparity_regression 得初始视差
  loop 迭代 valid_iters 次
    M->>G: 按当前视差采样几何编码特征
    M->>UP: update_block 输出 delta_disp 并累加
  end
  M-->>D: upsample_disp 上采样后的视差图
  D->>O: 保存 vis.png 并按 K.txt 的焦距与基线算 depth_meter.npy
  opt get_pc 为 1
    D->>O: 写出 cloud.ply 与去噪 cloud_denoise.ply
  end
```

图依据：`NVlabs/FoundationStereo@6e88068`（2026-12-07 核对），通读了 `readme.md` 运行步骤、`scripts/run_demo.py` 与 `core/foundation_stereo.py` 的 `forward` 流程，`extractor.py` / `geometry.py` / `update.py` 仅按 `forward` 中的调用关系标注、未逐行通读；未下载权重、未实际运行。另有 `scripts/run_demo_batch.py`、`make_onnx.py` 与 `run_demo_tensorrt.py` 的 ONNX / TensorRT 部署路径未在图中展开；本页其余方法（NBS 待发布，S²M² 等）未纳入此图。

## 工程实践

| 需求 | 推荐起点 | 备注 |
|------|----------|------|
| **今日可部署开源立体 FM** | [FoundationStereo](https://github.com/NVlabs/FoundationStereo) | NuRec 文档链、Isaac 生态；支持 `--scale 0.5` / `--valid_iters 16` 提速、`--hiera 1` 处理 >1K 图像；`make_onnx.py` + `run_demo_tensorrt.py` 在 RTX 3090 TensorRT FP16 约 **6×** 加速；实时控制可看衍生版 Fast-FoundationStereo |
| **高分辨率 / 置信度过滤 / 负视差** | [S²M²](https://github.com/junhong-3dv/s2m2) | 提供 S/M/L/XL（26.5M–406M）FP16/TensorRT 导出，原生联合输出置信度与遮挡掩码并支持 `--allow_negative`；注意仓内**无训练脚本**，仅作推理/微调参考外的前端选型 |
| **边缘低算力** | CREStereo（~9.5M） / S²M²-S（26.5M） | NBS 报 351.5M params（且未开源）— 非边缘向；FoundationStereo 也有 `11-33-40` ViT-S 与 NVIDIA TAO 商业轻量化权重 |
| **已有 IGEV 系管线** | Selective-IGEV 升级 | NBS 定性优于 Selective-IGEV |
| **评测** | 先定基准：室内精细 → ETH3D；驾驶 → KITTI；经典高分 → Middlebury；开放工业/程序 OOD → XYZ-IBD / SimpleProc | 指标不可横比；S²M² 实证指出 KITTI 2015 存在约 2 px LiDAR 真值噪声偏置 |
| **主动会聚人形头** | [CBS](../entities/paper-convergent-binocular-stereo.md) + [DIJIT](../entities/paper-notebook-dijit-a-robotic-head-for-an-active-observer.md) | parallel FM **不**覆盖 vergence 几何；CBS-BM 49 场景 |

## 局限与风险

- **NBS 未开源且受固定分辨率/正视差约束：** 论文 SOTA 与工程可用模型存在 **时间差**；且论文 §5 明确指出 NBS 仅预测**正视差**、推理需 resize/pad 到固定微调分辨率（966×546 或 1932×1330），全局 ViT 平方显存瓶颈使其无法在 Middlebury（2872×1984）或 Booster（3840×2160）原生尺度直接评测/推理。
- **FoundationStereo 计算与透明物边界：** 原版大模型在未量化时较重（A100 375×1242 约 0.7 s，SimpleProc-S 966×546 FP16 约 0.872 s / 6.74 GB），机器人高频闭环需启用 TensorRT FP16、降低 `--scale`/`--valid_iters` 或切换 Fast-FoundationStereo；FSD 训练集中完全透明物体仍有限。
- **S²M² 训练闭源与权重版本差异：** 官方仓库仅释放推理与 ONNX/TensorRT 导出脚本（无训练代码，非商业研究许可），且公开权重对应 Booster 透明物体扩展训练与 UNet refiner 改版，与论文 Middlebury/ETH3D 提交版存在实现差异。
- **校正与标定：** parallel 方法假设 **已校正平行双目**（S²M² 建议垂直视差 < 2 px，FoundationStereo 需提前去畸变与极线校正，不可左右图互换）；**会聚几何** 需 CBS 类算法 + 电机标定（见 [CBS](../entities/paper-convergent-binocular-stereo.md)）。
- **平行 vs 会聚：** 固定 rig 优先 parallel FM；**主动 vergence 人形头** 不应硬套 parallel rectification。
- **Sim2Real：** 深度噪声对 manipulation 比 loco 更敏感（参见 [REGRIND](../methods/regrind-retargeting-guided-rl.md) 等线的 sim2real 讨论）。

## 关联页面

- [FoundationFlow](../entities/paper-foundationflow.md)：使用双目估计的深度及相邻 RGB 帧共同估计三维场景流，非单帧视差模型。

- [StereoViT](../entities/paper-stereovit.md)：用单次前向估计视差，并将可复用的双目特征接入操作策略。

- [NBS（No Bias Stereo）](../entities/paper-nbs-no-bias-stereo.md) — 本页范式锚点
- [DINOv2](../entities/paper-dinov2.md) / [DPT](../entities/paper-dpt.md) — NBS 骨干与头
- [NVIDIA NuRec](../entities/nvidia-nurec.md) — FoundationStereo 机器人重建栈
- [EATR-Stereo](../entities/paper-eatr-stereo.md) — 人形 **双目 + VLA** 另一路线（策略内融合，非 metric stereo FM）
- [Convergent Binocular Stereo（CBS）](../entities/paper-convergent-binocular-stereo.md) — **会聚主动双目** metric 深度 + CBS-BM
- [DIJIT](../entities/paper-notebook-dijit-a-robotic-head-for-an-active-observer.md) — CBS 硬件同系主动头
- [State Estimation](../concepts/state-estimation.md) — 深度在估计链中的位置
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 本页是其 ① 传感与标定层的「双目怎么选视差算法」分支：先由该闭环判断要不要 3D/深度、要不要走双目，再回本页在 FoundationStereo / CREStereo / NBS 之间定档

## 参考来源

- [NBS 论文摘录](../../sources/papers/nbs_arxiv_2608_28933.md)
- [立体匹配生态书目](../../sources/papers/stereo_matching_ecosystem_bibliography.md)
- [FoundationStereo 仓归档](../../sources/repos/nvlabs_foundation_stereo.md)
- [S²M² 仓归档](../../sources/repos/s2m2.md)

## 推荐继续阅读

- NBS 项目页：<https://intrinsic-experimental.github.io/nbs-website/>
- FoundationStereo：<https://nvlabs.github.io/FoundationStereo/>
- S²M² 项目页：<https://junhong-3dv.github.io/s2m2-project/>
- ETH3D benchmark：<https://www.eth3d.net/low_res_two_view.php>

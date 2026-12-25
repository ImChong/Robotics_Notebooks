---
type: entity
project_id: cupid-3d-reconstruction
arxiv: "2510.20776"
project: https://cupid3d.github.io/
code: https://github.com/cupid3d/Cupid
weights: https://huggingface.co/hbb1/Cupid
status: complete
updated: 2026-12-24
tags: [paper, 3d-reconstruction, 3d-generation, camera-pose, flow-matching, real2sim, hku, transcengram, tencent]
summary: "CUPID（CVPR 2026 Highlight）从单张图片联合生成规范 3D 占据和 UV 对应，恢复对象中心相机，再将定位的像素特征注入细节生成；输入视角 PSNR 30.05/28.68 dB（Toys4k/GSO），能合成组件场景，但不可见面是生成假设，非米制测量。"
original: ../../sources/papers/cupid-arxiv-2510-20776.md
sources:
  - ../../sources/papers/cupid-arxiv-2510-20776.md
  - ../../sources/sites/cupid3d.md
  - ../../sources/repos/cupid3d.md
related:
  - ./paper-gensfm.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/object-6d-pose-estimation.md
  - ./paper-vggt-visual-geometry-grounded-transformer.md
---

# CUPID：联合物体与相机位姿的生成式三维重建

**CUPID: Generative 3D Reconstruction via Joint Object and Pose Modeling**（[arXiv:2510.20776v2](https://arxiv.org/abs/2510.20776v2)，[项目](https://cupid3d.github.io/)，[GitHub](https://github.com/cupid3d/Cupid)，[预训练模型](https://huggingface.co/hbb1/Cupid)，CVPR 2026 Highlight）。

## 一句话定义

输入一张物体 RGB 图像（可附分割 mask），先联合生成规范坐标系中的粗三维占据和每个体素的像素投影，再反解相机内外参，用相机对齐的图像特征生成纹理及几何细节，输出可重渲染的完整对象及相机。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CUPID | in-CUbe PIxel Distribution | 体素 UV 分布表示相机投影 |
| PnP | Perspective-n-Point | 从 3D–2D 对应求解相机 |
| DLT | Direct Linear Transformation | 论文/代码默认投影矩阵线性求解 |
| PAC | Pose-Aligned Conditioning | 按相机投影对齐局部像素特征 |
| CFM | Conditional Flow Matching | 条件流速度场学习 |
| SLat | Structured Latent | TRELLIS 稀疏结构化 3D 潜变量 |
| CFG | Classifier-Free Guidance | 条件引导采样 |

## 为什么重要

3D 生成模型往往输出规范姿态的完整物体却不提供与输入照片关联的相机；普通重建方法能贴合可见几何，但往往未生成完整背面。CUPID 将形状和拍摄相机一同采样，使重建结果既有生成先验又能重投影到照片。这有助于真实场景资产建模，但不等于得到真实物体的绝对尺寸、材质物性或可信的遮挡几何。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 香港大学（HKU）、Transcengram、腾讯（Tencent） |
| 作者 | Binbin Huang、Haobin Duan（共同一作）、Yiqun Zhao、Zibo Zhao、Yi Ma、Shenghua Gao（通讯） |
| 论文 | arXiv v2 2025-11-24；[CVPR 2026 官方大会指南](https://media.eventhosts.cc/Conferences/CVPR2026/CVPR_main_conf_2026_15.pdf#page=46) 517号 Highlight |
| 训练 | ABO / HSSD / 3D-FUTURE / Objaverse-XL 子集约 26 万资产、每个 24 渲染视角；TRELLIS init；32 GPU 约一周（论文报告） |
| 输入输出 | 单张 RGB/RGBA + 可选实例 mask → mesh/3DGS/radiance field + K、[R|t]；组件组合可输出 GLB 和 metadata |
| 开源 | 官方 MIT 根许可，已发布 inference 源码、模型、训练模块和 cfg；完整论文训练数据/评估入口未见；公开多物体明确限无遮挡资产 |

## 核心原理与流程总览

```mermaid
flowchart TB
  img["单张 RGB 或实例 mask"] --> dino["DINOv2 全局条件 + 原图特征"]
  dino --> gs["Stage 1 联合 occupancy + UV latent flow"]
  gs --> dec["解码 64³ occupancy 和 UV cube"]
  dec --> pts["3D voxel 与归一化 2D UV 对应"]
  pts --> cam["DLT / RQ 求相机内外参"]
  cam --> pac["投影活跃 voxel → 双线性采局部像素特征"]
  dino --> pac
  dec --> gl["Stage 2 稀疏 SLat flow"]
  pac --> gl
  gl --> geom["解码 Mesh / 3DGS / radiance field"]
  cam --> rerender["输入位姿重渲染"]
  geom --> rerender
  geom --> compose["多个对象 + MoGe 深度 → 相似变换合成"]
```

- **联合生成而非回归一个确定姿态。** 用条件流匹配学习 p(O, θ | I)，O 是规范坐标系物体，θ 为对象中心相机；G_S 在体素层表示两个量，occupancy 表示哪里有物体，UV 表示该体素投影至图中哪里。UV 64³ 经过 VAE 压为 16³ latent，和形状 latent 一起采样。一个像素对多个 voxel 可能是同一条视线，不能用 UV 判断可见性和唯一深度。
- **求相机。** 收集活跃 voxel 对应的归一化像素，DLT 解 P∈R^(3×4)，分解成 3×3 K 与 [R|t]。实代码默认最少 6 点（并对过少 UV activation 扩阈值至 10），是线性 least-squares 而非 RANSAC。相机外参描述 object→camera，与机器人世界 frame 或米制物体 6D pose 仍需要外部标定/尺度锚。
- **PAC 细化。** 用 P 投影活跃 voxel，双线性采 DINOv2 1024-D 语义特征后经 SLatEncoder 压至 8-D，再采卷积低层特征（源码四层各 4-D），同 8-D noisy SLat 拼接送入 Stage 2，解码三维外观。图像约束减轻色漂和细节错位，不保证不可见区域真实。
- **扩展到组件。** 每个对象独立生成，规范坐标系的绝对尺度未知。论文先从 MoGe 获得全局 pointmap，以可见像素对应求每物体相似变换 (s,R,t)，放入共同相机系；源码先渲染 mesh depth、腐蚀 mask、与 MoGe 同像素反投影做 scale alignment。分割基础模型需独立提供 mask。论文遮挡版引入随机 mask 及局部条件修改，但公开 README 目前多对象仅支持 non-occluded。多视图共享物体 latent 是论文示例，完整多视图量化后续见 GenSfM，不能把单图 API 的 `num_samples` 当多视角输入。

## 实验与评测

arXiv v2 §5：Toys4k 约 3k 合成、GSO 约 1k 实物；表 1 是 scale–shift 对齐后的可见点云指标（VGGT 使用真值 mask），并非绝对世界坐标误差。

## 与重建基线对比

| 方法 | Toys4k CD mean / med | GSO CD mean / med | Toys4k / GSO 输入 PSNR (dB) |
|---|---|---|---|
| VGGT（仅可见） | 1.144 / .498 | 1.396 / .388 | — |
| MoGe（仅可见） | 1.284 / .581 | 1.743 / .575 | — |
| OpenLRM | 2.726 / 1.291 | 3.741 / 1.858 | 26.41 / 25.79 |
| CUPID | 2.534 / .236 | 1.823 / .434 | 30.05 / 28.68 |

- CUPID 相对 OpenLRM，GSO 可见 CD mean 降约 51%；VGGT mean 仍更低，不能称所有指标战胜所有方法。输入 PSNR 对 OpenLRM 增益 Toys4k 3.64 dB、GSO 2.89 dB。完整物体 novel view CLIP 分数 B/16 .9501、L/14 .9291（TRELLIS .9465/.9210），只证明语义相似度而非遮挡面测量正确。
- 表 4 PAC 消融：使用第一阶段采样几何/相机，无 PAC 27.47 dB 到完整方法 30.05 dB；GT pose 条件则 31.84 到 34.86。附录 A.1 表 5：UV volume 编解码后的 DLT 重投影 mean .0009（归一像素），RRE .46°、RTE .45°、RFov .15°；这是编码恢复误差，不是端到端任意 RGB pose 精度。
- 后续 CVPR 正式补充材料搜索索引片段另报表5 mean .0004 / .36° / .35° / .10°，Toys4k 子集经 GT ICP 对齐的新视角 PSNR 21.84 vs TRELLIS 20.94；ABO fixed-camera 对照 CD mean 6.050 vs decoupled .864。直链正文与补充 PDF 访问失败，不能把未取得完整版本当已通读；此处与 arXiv v2 主评测分版说明。[证据边界](../../sources/papers/cupid-arxiv-2510-20776.md)。

## 结论

**将相机作为三维生成变量，并把像素证据定位到体素，适合生成式资产重建；但规范空间、可见性和物理尺度需要另行验收。**

1. UV cube 不是纹理图，而是 3D voxel → 2D 像素投影坐标。
2. 生成式物体完整性与真值可见深度准确度是两个评测维度，不能互相替代。
3. PAC 同时依赖估计相机和低阶视觉细节；消融中只使用全局条件明显弱于完全对齐模型。
4. 组件布局依赖全局深度先验提供尺度关系，不是由任意单图直接恢复真实尺寸。
5. 机器人使用生成资产前，需要测量校准、collision proxy、质量/惯量、关节和实际闭环验收。

## 源码运行时序图

固定 [ed7a102](https://github.com/cupid3d/Cupid/tree/ed7a1022ef8c492e7880afab0a9051fced99b5d5)，[HF pipeline](https://huggingface.co/hbb1/Cupid/blob/1191de37cc33b60273a631d4e07fbbe7cee798c1/pipeline.json)。

```mermaid
sequenceDiagram
    autonumber
    actor U as example.py
    participant P as Cupid3DPipeline
    participant I as ImageProcessor / ImageEncoder
    participant S as SparseStructureFlowModel / Decoder
    participant D as CameraPoseDecoder
    participant L as ElasticVisualLatentConditioningSLatFlowModel
    participant E as Decoders / save_mesh
    U->>P: from_pretrained hbb1/Cupid, cuda, run(image)
    P->>I: alpha or rembg, crop, encode DINO + RGB
    I-->>P: cond + visual features
    P->>S: Euler flow sampling, decode occupancy + UV
    S-->>P: active coords + UVs
    P->>D: decode_uv via calibrate_camera_dlt
    D-->>P: K / extrinsic
    P->>L: reproject voxels, sample structured latent
    L-->>P: sparse SLat
    P->>E: decode formats, de_crop pose
    E-->>U: mesh / gaussian / radiance field / pose
    U->>E: render_pose and save_mesh
    E-->>U: sample.png, mesh0.glb, metadata.json
```

`example_multi.py` 逐 mask 重建后 `Aligner.align` 渲染 depth，MoGe 提供共享深度，再用对应点 similarity alignment；`export_meshes`/`compose_mesh_from_metadata` 生成可视 GLB。示例源码图片和 mask 来自不同场景，README 是同图配对；需要修正本地示例输入，而非已成功跑通。

## 工程实践与局限

- 运行模型需 NVIDIA GPU ≥16 GB （README：A100/A6000），HF pipeline 九个模型权重文件约 5.964 GB（5.55 GiB），另 DINOv2 和 SLat encoder；RTX3070 8 GB 不能由权重文件大小推断默认配置可运行。公开实际采样配置 25 steps/阶段、CFG 5/5、interval [.5,1]、rescale_t 3；预印本写 7.5/3。二者不可混作相同复现参数。
- 输出 `pose` 内参 3×3、外参 4×4，原图先补方形/裁切，`de_crop` 再恢复内参；需注意坐标约定、像素归一化，以及外参是 object-to-camera，而非已经标定的机器人世界 6D pose。
- 论文遮挡增强、共享多视角 latent 和真机使用属于研究扩展，公开 `run` 未暴露多图/独立遮挡 mask；场景分割错误与尺度对齐误差会传播。当前无物性、质量、惯量或运动约束验证，无机械臂成功率。灯光会烘焙到纹理，中心化训练对偏心图像欠稳。
- 本次实际阅读源码与公开配置、静态语法验证，未下载多 GB 模型、未 GPU inference，也未运行真机。CVPR 正式 PDF 及补充全文的直链访问受阻，仅完成可获得的 arXiv 16 页原文及可用索引核查。

## 关联页面

- [GenSfM](./paper-gensfm.md)：同团队后继多视图联合去噪，不与 CUPID 同一论文身份。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：可见几何与生成式补全的差异。
- [物体 6D 位姿估计](../methods/object-6d-pose-estimation.md)：恢复对象中心相机不等同度量空间本体位姿。
- [VGGT](./paper-vggt-visual-geometry-grounded-transformer.md)：可见点图及相机回归基线/多视图辅助。
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)：视觉资产需进一步验证物理和坐标尺度。

## 参考来源

- [论文原文核对](../../sources/papers/cupid-arxiv-2510-20776.md)
- [官方项目核对](../../sources/sites/cupid3d.md)
- [源码/权重核对](../../sources/repos/cupid3d.md)

## 推荐继续阅读

- [论文 §3–5 与附录 A](https://arxiv.org/pdf/2510.20776v2)：细化条件、相机和评测协议。
- [官方 inference 入口](https://github.com/cupid3d/Cupid/blob/ed7a1022ef8c492e7880afab0a9051fced99b5d5/example.py)：重建调用与导出。

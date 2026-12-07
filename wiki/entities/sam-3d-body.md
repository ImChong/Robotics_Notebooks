---
type: entity
tags: [perception, human-mesh-recovery, mhr, foundation-model, meta, single-image, promptable, open-source, motion-capture]
status: complete
arxiv: "2602.15989"
updated: 2026-12-07
related:
  - ./paper-fab.md
  - ./instanthmr.md
  - ./paper-biomechanical-3d-body.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ./sam3dbody-cpp.md
  - ../methods/wilor.md
  - ../methods/genmo.md
  - ../concepts/motion-retargeting-pipeline.md
  - ../concepts/whole-body-tracking-pipeline.md
  - ../methods/motion-retargeting-gmr.md
  - ./gnm-head.md
  - ./tennis-vision.md
sources:
  - ../../sources/papers/sam_3d_body_arxiv_2602_15989.md
  - ../../sources/repos/sam-3d-body.md
  - ../../sources/sites/meta-sam3d-body.md
  - ../../sources/repos/instanthmr.md
original: ../../sources/papers/sam_3d_body_arxiv_2602_15989.md
summary: "SAM 3D Body（3DB）是 Meta 发布的可提示单图全身人体网格恢复基础模型：基于 MHR 参数化解耦骨架与表面，encoder–decoder 架构支持 2D 关键点/mask 引导，在 3DPW/EMDB 等基准报告 SOTA 级误差，并开放 checkpoint、数据集与 Hugging Face 推理接口。"
---

# SAM 3D Body（3DB）

**SAM 3D Body（3DB）**（arXiv:2602.15989，Meta Superintelligence Labs）是 **SAM 3D** 产品线中的 **人体支路**：从 **单张 RGB**（可选 **2D 关键点 / mask** 提示）恢复 **全身网格**，覆盖 **身体、双脚与双手**。网格采用 **[Momentum Human Rig（MHR）](https://github.com/facebookresearch/MHR)**——将 **骨骼** 与 **表面形状** 解耦，相对传统 SMPL 族更利于 rig 解释与下游动画导出。与 [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) 并列时，可把人–物重建 **对齐到同一坐标系**，服务场景级 embodied 感知。

## 一句话定义

**SAM 家族式可提示 HMR**：单图 → MHR 全身参数 + 网格，强调野外泛化、手脚细节与开放权重/数据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SOTA | State of the Art | 当前最优水平 |
| RGB | Red-Green-Blue | 彩色图像通道，常与深度 (RGB-D) 配合 |
| SMPL | Skinned Multi-Person Linear Model | 常见人体参数化模型与重定向源 |
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |
| ONNX | Open Neural Network Exchange | 跨框架神经网络模型交换格式 |
| GMR | General Motion Retargeting | 把人体/视频动作重定向为机器人可执行参考 |

## 为什么重要

- **机器人感知上游**：单目视频/图像 → **一致的人体 3D 姿态** 是 [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md) 与 [Whole-Body Tracking](../concepts/whole-body-tracking-pipeline.md) 的常见输入；3DB 把 **手–脚–躯干** 放在同一 MHR 表示里，减少「全身 SMPL + 独立手部网络」拼接误差。
- **可提示 = 可纠错**：类似 SAM 的 **keypoint / mask** 条件让操作者或上游检测器在遮挡、截断帧上 **引导推理**，适合半自动标注与遥操作质检。
- **工程生态已成型**：官方 PyTorch + Hugging Face checkpoint；社区 [SAM3DBody-cpp](./sam3dbody-cpp.md) 提供 **ONNX + 零 Python 运行时** 与 **BVH 动捕导出**；[InstantHMR](./instanthmr.md) 在 **同一 MHR 标注** 上训练 **单文件 ONNX**（~5 ms/帧 HMR），适合实时 demo 与边缘部署。
- **与生成式运动模型分工明确**：[GENMO](../methods/genmo.md) 等偏 **时序 SMPL 生成/估计**；3DB 偏 **单帧（或可逐帧）几何 HMR**，二者可在视频管线上串联（3DB 逐帧 + 时序平滑 / 生成模型补洞）。
- **生物力学延伸**：[Biomechanical 3D Body](./paper-biomechanical-3d-body.md)（arXiv:2608.29928）在 3DB 上增加生物力学预测头，用 MuJoCo+JAX IK 蒸馏 **临床语义关节角** —— 网格恢复与生物力学分析的分叉点。

## 核心结构

| 模块 | 作用 |
|------|------|
| **Encoder–decoder** | 图像特征 → MHR 姿态/形状/相机参数 |
| **MHR** | 身体 + 脚 + 手的参数化网格；与 SMPL 族不同的骨架–表面解耦设计 |
| **提示接口** | 2D keypoints、masks 等辅助条件（user-guided） |
| **检测 / 相机** | 默认人体检测（ViTDet 或 **SAM3** 检测器对齐 playground）；**MoGe2** 等 FOV 模块估计相机 |
| **数据与标注** | 多阶段：可微优化、多视角几何、稠密关键点、data engine 覆盖罕见姿态 |

### 公开 checkpoint 指标（README，2025-11-19）

| Backbone | 3DPW MPJPE | EMDB MPJPE | RICH PVE | Freihand PA-MPJPE |
|----------|------------|------------|----------|-------------------|
| DINOv3-H+ (840M) | 54.8 | 61.7 | 60.3 | 5.5 |
| ViT-H (631M) | 54.8 | 62.9 | 61.7 | 5.5 |

（另有 COCO / LSPET PCK 等；详见官方 README 表。）

## 流程总览（单图推理）

```mermaid
flowchart LR
  IMG[单张 RGB] --> DET[人体检测<br/>ViTDet 或 SAM3]
  DET --> ENC[Encoder<br/>DINOv3-H+ / ViT-H]
  PROMPT[可选：2D 关键点 / mask] --> DEC[Decoder + MHR 头]
  ENC --> DEC
  FOV[相机 / FOV 估计<br/>如 MoGe2] --> DEC
  DEC --> MHR[MHR 参数<br/>身体·脚·手]
  MHR --> MESH[网格顶点 / 70 关键点]
  MESH --> DOWN[下游：BVH / GMR / 标注 / IL]
```

## 源码运行时序图

官方推理入口（README 快速开始）：`python demo.py --image_folder <path_to_images> --output_folder <path_to_output> --checkpoint_path ./checkpoints/sam-3d-body-dinov3/model.ckpt --mhr_path ./checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt`（可加 `--detector_name sam3`）。

```mermaid
sequenceDiagram
    autonumber
    participant D as demo.py
    participant B as build_models.load_sam_3d_body
    participant E as SAM3DBodyEstimator
    participant T as tools.HumanDetector和FOVEstimator
    participant M as SAM3DBody
    participant V as tools.vis_utils

    D->>B: 读 model_config.yaml 并加载 model.ckpt 和 mhr_model.pt
    B-->>D: 返回 model 与 model_cfg
    D->>T: 按参数构建 vitdet 检测器、sam2 分割器、moge2 FOV 估计器
    D->>E: 用 model 与可选模块构造 SAM3DBodyEstimator
    loop 文件夹内每张图片
        D->>E: process_one_image 传入 image_path 与 bbox_thr
        E->>T: run_human_detection 得到人体框
        opt use_mask 为真且分割器可用
            E->>T: run_sam 由框生成 mask
        end
        E->>E: prepare_batch 做 TopdownAffine 裁剪
        E->>T: get_cam_intrinsics 估计相机内参
        E->>M: run_inference 的 full 模式
        M->>M: body 解码器出初始 MHR 与手框，左手翻转后再用 hand 解码器各跑一次
        M->>M: 以腕和肘 2D 关键点为提示再跑 body 解码器，并按阈值替换手部参数
        M-->>E: 返回 MHR 的 pred_vertices、pred_keypoints_3d、pred_cam_t 等
        E-->>D: 每个人一个输出字典
        D->>V: visualize_sample_together 渲染网格
        D->>D: cv2.imwrite 保存渲染图到 output_folder
    end
```

图依据：`facebookresearch/sam-3d-body@b5c765a`（2026-12-07 核对），通读了 `README.md` 运行步骤、`demo.py`、`sam_3d_body/build_models.py`、`sam_3d_body/sam_3d_body_estimator.py`、`sam_3d_body/models/meta_arch/sam3d_body.py` 的 `forward_pose_branch` / `run_inference` / `run_keypoint_prompt`，以及 `tools/` 下检测、分割、FOV 构建器的入口签名；未下载权重（需 Hugging Face 申请访问）、未实际运行。

## 工程实践：与 WiLoR、GENMO 的关系

| 维度 | SAM 3D Body | [InstantHMR](./instanthmr.md) | [PEAR](./paper-pear-pixel-aligned-expressive-hmr.md) | [WiLoR](../methods/wilor.md) | [GENMO](../methods/genmo.md) |
|------|-------------|-------------------------------|------------------------------------------------------|------------------------------|------------------------------|
| 覆盖 | 全身 + 手脚（MHR） | 全身 MHR（70 关键点） | 全身 + 脸手（EHM-s / SMPL-X+FLAME） | 双手 MANO 级细节 | 时序 SMPL 估计/生成 |
| 输入 | 单图（可提示） | 224² crop（RF-DETR） | 单图 256²，无裁剪 | 单图/逐帧视频 | 视频/2D/文本/音乐等多模态 |
| 速度 | 重型基础模型 | **~5 ms HMR**（ONNX） | **>100 FPS**（论文） | 逐帧手部 | 时序模型 |
| 典型下游 | 动捕 BVH、重定向 | 实时 ONNX / Rerun demo | 实时虚拟人 / 低延迟动捕 | 灵巧操作、ExoActor 双手支路 | 长序列运动合成、跟踪参考 |

**实践建议**：需要 **手指精细语义** 时仍可用 WiLoR 补强；需要 **长时一致轨迹** 时在 3DB 逐帧输出上加时序滤波（见 [SAM3DBody-cpp](./sam3dbody-cpp.md)）或接 GENMO 类模型。仅头脸参数化生成/语义控制时，可对照 Google 开源的 [GNM Head](./gnm-head.md)（3DMM 生态，Apache 2.0）。

## 常见误区或局限

- **不是物理仿真器**：输出运动学网格与相机系平移，**不含接触力、地面约束**；落地机器人需 [Motion Retargeting](../concepts/motion-retargeting.md) 与物理筛选。
- **许可**：SAM License，商业集成需单独审阅；与 Meta 其他 SAM 产品许可策略一致。
- **单帧 vs 视频**：官方 demo 以 **单图** 为主；视频应用需自行 **跟踪 + 时序平滑**（社区 C++ 仓提供多人体 BVH 与离线五遍管线）。
- **与 SMPL 生态**：MHR 关节命名与 SMPL→机器人工具链（如 [GMR](../methods/motion-retargeting-gmr.md)）之间可能需要 **显式转换** 或 BVH 中间格式。

## 关联页面

- [FAB](./paper-fab.md) — SAM 3D Body蒸馏、稠密表面点、接触估计与G1动作参考生成。

- [InstantHMR](./instanthmr.md) — SAM 3D Body GT 训练的轻量 ONNX 学生
- [SAM3DBody-cpp](./sam3dbody-cpp.md) — ONNX 实时推理、BVH 导出、Blender 插件
- [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md) — 视频估计上游节点
- [Whole-Body Tracking Pipeline](../concepts/whole-body-tracking-pipeline.md) — 参考运动采集阶段
- [WiLoR](../methods/wilor.md) — 手部专用估计互补
- [GENMO](../methods/genmo.md) — 时序人体运动生成/估计对照
- [GMR](../methods/motion-retargeting-gmr.md) — SMPL/MHR 序列 → 机器人重定向
- [GNM Head](./gnm-head.md) — 参数化头脸 3DMM（与全身 HMR 粒度互补）
- [Tennis-Vision](./tennis-vision.md) — 可选姿态后端：遮挡臂覆盖 100%，但正反手比 MediaPipe 更差（推断的拍位毁掉判别信号）

## 推荐继续阅读

- 项目页：<https://ai.meta.com/sam3d/> · 论文页：<https://ai.meta.com/research/publications/sam-3d-body-robust-full-body-human-mesh-recovery/>
- 论文：<https://arxiv.org/abs/2602.15989>
- 官方仓库：<https://github.com/facebookresearch/sam-3d-body>
- MHR：<https://github.com/facebookresearch/MHR>
- Hugging Face 权重：<https://huggingface.co/facebook/sam-3d-body-dinov3> · ViT-H：<https://huggingface.co/facebook/sam-3d-body-vith> · 数据集：<https://huggingface.co/datasets/facebook/sam-3d-body-dataset>

## 参考来源

- [SAM 3D Body（arXiv:2602.15989）](../../sources/papers/sam_3d_body_arxiv_2602_15989.md)
- [SAM 3D Body 官方仓库](../../sources/repos/sam-3d-body.md)
- [Meta SAM 3D Body 项目页](../../sources/sites/meta-sam3d-body.md)
- [InstantHMR 仓库](../../sources/repos/instanthmr.md)

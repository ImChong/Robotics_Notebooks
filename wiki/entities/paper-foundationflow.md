---
type: entity
project_id: foundationflow
tags: [paper, nvidia, scene-flow, rgb-d, optical-flow, dinov3, visual-perception, sim2real]
status: complete
updated: 2026-12-24
arxiv: "2612.02196"
project: https://nvidia-isaac.github.io/FoundationFlow/
code: https://github.com/nvidia-isaac/FoundationFlow
weights: https://huggingface.co/nvidia/FoundationFlow
dataset: https://huggingface.co/datasets/nvidia/FoundationFlow-Synthetic-Dataset
original:
  - ../../sources/papers/foundationflow_arxiv_2612_02196.md
sources:
  - ../../sources/papers/foundationflow_arxiv_2612_02196.md
  - ../../sources/sites/foundationflow-project.md
  - ../../sources/repos/foundationflow.md
  - ../../sources/models/foundationflow.md
  - ../../sources/datasets/foundationflow-synthetic-dataset.md
related:
  - ../methods/stereo-matching-foundation-models.md
  - ../methods/robot-visual-perception.md
  - ../methods/visual-3d-reconstruction.md
  - ./paper-foundationgeo.md
  - ../../roadmap/depth-real2sim.md
summary: "FoundationFlow 将两帧 RGB-D 直接回归成逐像素光流与逆深度变化，以冻结 DINOv3 供跨域匹配、鲁棒相机运动供软先验，在全仿真训练后对六域进行零样本场景流评测。"
---

# FoundationFlow：两帧 RGB-D 到稠密米制场景流

## 一句话定义

给定两张同内参 RGB-D 图像，预测源像素的二维位移与逆深度变化，再回投影求三维位移，而不强制每个像素服从局部刚体变换。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SF | Scene Flow | 场景流；KITTI/Spring 中也指联合异常像素率 |
| EPE | End-Point Error | 光流或三维运动终点误差 |
| FFSD | FoundationFlow Synthetic Dataset | 人体与机器人合成场景流训练数据 |
| ConvGRU | Convolutional Gated Recurrent Unit | 多尺度迭代流场更新 |
| MAD | Median Absolute Deviation | 鲁棒估计背景流和逆深度噪声 |

## 为什么重要

连续帧的像素位移不能直接当物体三维位移。抓取过程中的关节运动、物体变形、相机自运动与遮挡同时存在，简单从二维匹配加两帧深度 lift 容易放大深度不一致。FoundationFlow 将图像匹配与深度变化联合估计，可作为视觉感知、动态重建与运动标签的上游，不直接输出动作或控制命令。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 英伟达（NVIDIA） |
| 论文 | 2026-12-01 arXiv v1，24 页 |
| 作者 | Tianwei Shen、Aleksandr Efitorov、Zixi Liu、Daniel Zou、Soha Pouya、Stan Birchfield、Bowen Wen、Hesam Rabeti |
| 公开状态 | 2026-12-21 源码与模型发布；训练代码未见，权重和 FFSD 数据文件均需登录及接受许可；NVIDIA 原创新增代码/权重限非商业研究 |

## 核心原理

### 输入、输出与参考系

| 张量 | 形状（单帧对） | 单位与意义 |
|---|---|---|
| RGB1/RGB2 | H×W×3 | RGB uint8 |
| D1/D2 | H×W | 光轴 Z 深度（m），缺失深度可标 0 |
| K | 3×3 | 两帧相同内参 fx、fy、cx、cy |
| flow2d | H×W×2 | (du,dv)，px |
| inverse_depth_change | H×W | Δρ=ρ2−ρ1，ρ=1/Z，1/m |
| flow3d | H×W×3 | 两个相机坐标端点之差，m |
| depth2 | H×W | 源像素对应表面点在第二帧的深度，m；非第二帧同索引深度 |

源点 p=(u,v) 与预测终点 p'=(u+du,v+dv)。用 Z1 和 Z2=1/(1/Z1+Δρ) 反投影，再求端点差；公开代码还限制预测深度倍率最高 10。虽然 API 文档称 frame-1 camera frame，实际 `backproject_projective_flow` 直接对两帧光学相机坐标端点做差，会包含相机自运动。若要世界系物体自身位移，须利用两帧相机位姿将两端点变换到同一世界系再作差；项目页的去自运动箭头是另处理的可视化。

### 特征、迭代与相机运动

1. 冻结 DINOv3 ViT-L/16 取两帧中间层特征；上下文用源帧层 23/17/11/4 构造 stride 16/8/4/2 四级（256D 隐状态 + 768D 上下文），匹配使用层 17/11 和浅 CNN，四级通道 160/128/96/64。局部细节由 CNN 保留。
2. 四级 ConvGRU 分别迭代 4/5/5/6 次。每步在当前终点附近半径 4 的两级相关金字塔查询（162 个相关通道），输入深度一致性残差；用加权 Gauss–Newton 对当前流拟合单个全图 SE(3)，编码 9 通道证据作为软输入。输出增量直接改三维投影流，不固定输出为刚体群。凸上采样时二维位移乘 2，逆深度变化不随分辨率变化。
3. 最终融合在不改二维流的前提下，按背景噪声及像素偏离相机运动估计程度混合网络逆深度变化与相机几何推导值。含 25 步鲁棒拟合与 1024 个三点假设初始化；属于无训练的启发式融合。
4. 训练阶段冻结骨干，对 20 次全分辨率迭代预测按 0.8 的指数衰减加权监督；500k steps、8×H100（约 550 GPU 小时）。五公开合成来源加 FFSD，共 2,191,658 RGB-D 配对；FFSD 用 Isaac Sim 渲染 Franka、Galbot、AgiBot 和蒙皮人体。只有 FoundationFlow 自身的学习阶段使用模拟数据，不据此断言其冻结视觉骨干完全没有真实图像先验。

## 流程总览

```mermaid
flowchart TD
  Frames["双帧 RGB"] --> DINO["冻结 DINOv3"]
  Frames --> CNN["浅 CNN 保留细节"]
  DINO --> Ctx["源帧上下文四级金字塔"]
  DINO --> Match["匹配四级金字塔"]
  CNN --> Match
  Depth["双帧深度和共享内参"] --> Residual["深度一致性残差"]
  Match --> Corr["局部相关查询"]
  Ctx --> GRU["ConvGRU 四级增量更新"]
  Corr --> GRU
  Residual --> GRU
  GRU --> Estimate["当前投影流 du dv Δρ"]
  Estimate --> Residual
  Estimate --> Rigid["鲁棒全图刚体运动拟合"]
  Rigid --> GRU
  Estimate --> Fusion["相机运动融合 仅修正 Δρ"]
  Fusion --> Lift["米制回投影"]
  Depth --> Lift
  Lift --> Out["光流、逆深度变化、三维流"]
  Truth["合成逐像素标注"] -. "训练监督" .-> Estimate
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant D as scripts/run_demo.py
    participant A as FoundationFlow.predict
    participant F as model/factory.py
    participant B as Backbone.forward_pair
    participant M as FoundationFlowMotionHead
    participant R as CorrBlock / fit_rigid_motion
    participant U as DirectFlowUpdateBlock
    D->>F: from_pretrained 读配置、权重、设备
    F-->>D: eval 模型
    D->>A: 两 RGB、两深度、共享内参
    A->>A: 转 batch、深度缩放、padding 至16倍数
    A->>B: forward_pair 提取匹配和冻结特征
    B-->>M: 两帧 matching 与 DINO 特征
    loop 四尺度各 4/5/5/6 次
        M->>R: 局部相关和单刚体拟合
        R-->>M: 匹配与先验证据
        M->>U: flow、深度残差与先验
        U-->>M: Δflow
        M->>M: 累积更新，尺度末凸上采样
    end
    M->>M: camera_motion_fusion_postprocess
    M-->>A: DenseProjectiveFlow
    A->>A: 裁剪与 backproject_projective_flow
    A-->>D: SceneFlow
    D->>D: 保存 npz 与 visualization.png
```

依据 [固定源码](../../sources/repos/foundationflow.md) 的 `api.py`、`model/foundationflow.py`、`backbone.py`、`motion/direct_head.py` 等，不推定未公开训练入口。

## 评测

作者表 2，同一训练 checkpoint、六个未参与训练或模型选择的域；不同方法尽量共享输入深度和评分口径。

| 数据及测试规模 | 共享深度 | 评分主要区域 | 结果 |
|---|---|---|---|
| KITTI 43 对 | FoundationStereo | 有效真值（含出界） | SF 5.51% |
| Spring 90 对 | FoundationStereo 半分辨率 | 有效真值，1px 阈值 | SF 13.71% |
| ADT-Flow 536 对 | 数字孪生深度 | 背景及刚体 | EPE3D 5.77 mm |
| Dynamic Replica 600 对 | 渲染深度 | 动态人/动物像素 | EPE3D 1.48 mm |
| Panoptic 1,590 对 | MegaSaM 按视频尺度对齐 | 可见稀疏轨迹 | EPE3D 24.36 mm |
| DROID-Flow 355 对 | FoundationStereo | 移动≥2px 且有效的机器人像素 | EPE3D 3.26 mm；EPE2D 2.611px |

DROID-Flow 真值来自 61 条真实轨迹的关节、相机标定及 FR3/Robotiq 2F-85 网格投影（9 实验室）；仅有效移动机器人区域评分，并不验证物体抓放。KITTI、Spring 用公开训练帧/场景，未使用官方测试服务器。

## 跨域评测对比与消融

Spring 训练数据专用 MS-RAFT-3D 达 12.94%，Panoptic EPE3D 23.92mm 也低于本文 24.36mm。论文图 6 与 MS-RAFT-3D 同用新相关核，RTX 6000 Ada 0.55s/KITTI pair、4.11s/Spring pair；发布 README BF16 + compile 则约 0.175s、0.903s，后者排除编译与深度估计，不是端到端感知频率。短预算消融 FFSD 使 DROID EPE2D 4.279→3.129 px，但 Panoptic 非全指标获益；去刚体先验 KITTI SF 6.43%→9.68%。

## 结论

作者证据支持将鲁棒相机运动作为可学习的软输入证据，而让场景流输出本身保留非刚体自由度。

- 不把某个域的 3.26mm 直接写成机械臂末端定位精度或操作成功率。
- 同输入深度对照，以及清晰的有效像素、物体独立运动和相机运动定义，比只比较一张颜色图更重要。
- 对持物场景的机器人相机应同时测深度一致性、反光、遮挡和输出时延；深度错位可同时拉坏二维匹配。
- 公开训练数据含刚体重建输入及蒙皮运动，不能把每个 episode 都当已存的稠密真值文件或成功任务示范。
- 复现公开 checkpoint 需自行接受许可，分别记录精度/编译、GPU、分辨率与预处理时间，不把论文相对加速直接外推为 8GB 显卡性能。

## 工程实践

官方入口 `python scripts/run_demo.py --out_dir outputs/demo` 使用 DROID 示例并输出 npz 和可视化。室内默认深度 scale=2.0、Spring=2.31、KITTI=0.19（评测协议）；必须在样例及真实相机验证单位和源有效深度。数据卡 v1.0 发布 1,036 episodes（含 100 Agibot extra 未进论文训练和评测），人类为相邻对应与 matched_depth，机器人有几何 sidecar 重建轨迹。训练代码未提供；独立评测需重建外部数据约 190GB 并获得门控权重。本次仅核对源码与公开卡片，未运行模型。

## 局限与风险

运动模糊、镜面反射、跨帧深度不一致仍会造成伪运动；沿光轴运动但像素变化很小的点会被相机融合误作背景，主导运动对象太大可使 camera fit 失效。对超出有效源深度或边界的输出另设拒绝条件。算法是两帧估计，不等于长时程场景跟踪或世界模型，更不等于机器人闭环控制器。论文和数据卡的场景/筛选口径不同须分别核实。非商业研究许可不应当作自由商用开源。

## 关联页面

- [立体匹配基础模型](../methods/stereo-matching-foundation-models.md)：可为该模型提供两帧深度，不与时序场景流混用。
- [机器人视觉感知](../methods/robot-visual-perception.md)：前端标定与坐标系约束。
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 将 RGB-D 输入、三维运动估计与下游感知延迟放在同一条链路上阅读。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)：动态几何上游。
- [FoundationGeo](paper-foundationgeo.md)：单图米制点图与双帧运动预测分工。
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)：从感知几何到可用物理资产仍需后续建模验收。

## 参考来源

- [v1 原文与补充核对](../../sources/papers/foundationflow_arxiv_2612_02196.md)
- [官方项目](../../sources/sites/foundationflow-project.md)
- [官方源码与入口核对](../../sources/repos/foundationflow.md)
- [官方模型卡](../../sources/models/foundationflow.md)
- [FFSD 数据卡](../../sources/datasets/foundationflow-synthetic-dataset.md)

## 推荐继续阅读

- [FoundationFlow 论文原文](https://arxiv.org/pdf/2612.02196v1)
- [官方评测重建文档](https://github.com/nvidia-isaac/FoundationFlow/blob/62f8dfbddf5872aba05513385640edcb49d37aca/eval/README.md)

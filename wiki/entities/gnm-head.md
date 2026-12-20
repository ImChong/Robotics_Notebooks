---
type: entity
project_id: gnm-head
arxiv: "2607.23687"
project: https://google.github.io/GNM/head/index.html
tags: [perception, 3dmm, face-model, human-mesh, open-source, google, parametric-model]
status: complete
updated: 2026-12-20
related:
  - ./gnm-prediction.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ./sam-3d-body.md
  - ./hfhpe.md
  - ./paper-face-anything-4d-face-reconstruction.md
  - ./paper-shells-layered-surface-sampling.md
  - ../concepts/motion-retargeting-pipeline.md
  - ../methods/wilor.md
sources:
  - ../../sources/repos/gnm.md
  - ../../sources/papers/gnm_head_arxiv_2607_23687.md
original:
  - ../../sources/repos/gnm.md
  - ../../sources/papers/gnm_head_arxiv_2607_23687.md
summary: "GNM Head 是 Google GNM 生态首期开源的高保真参数化 3D 头脸统计模型，解耦身份、表情、头姿与平移，含眼球/牙齿/舌头解剖，并提供多深度学习后端与语义表情/身份采样。"
---

# GNM Head：参数化人头模型 / A Generative aNthropometric Model of the Human Head

## 一句话定义

**GNM**（**G**enerative a**N**thropometric **M**odel，读音类比 genome）是 Google 推进的 **参数化人体统计模型生态**；截至 2026-07-20，公开仓库 [google/GNM](https://github.com/google/GNM) 的首个完整子包是 **GNM Head**（`gnm/shape`）——从大规模 3D 扫描学习的 **高保真头部 3DMM**，在身份、表情、颈/眼头姿与全局平移上 **解耦控制**，并内置眼球、牙齿、舌头等内部几何。许可为 **Apache 2.0**，面向研究与商业集成。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GNM | Generative aNthropometric Model | Google 参数化人体统计模型族（生态名） |
| 3DMM | 3D Morphable Model | 用 PCA/统计形状空间表示人脸/人体几何 |
| JAX | Just After eXecution | Google 数值计算框架，GNM 可选后端之一 |
| HMR | Human Mesh Recovery | 从图像恢复参数化人体网格 |
| IK | Inverse Kinematics | 由姿态/形状参数驱动网格或 rig 的下游步骤 |

## 为什么重要

- **头脸几何的「生成式基因组」：** 相比仅外表面 SMPL-X/FLAME 拼装，GNM Head 强调 **统计形状空间 + 内部解剖** 与 **语义可控采样**（如按 "happy" 表情或人口统计属性生成身份），适合 avatar、数字人、AR/VR 与 **机器人社交头** 原型。
- **多框架后端：** 同一套 v3.0 资产可在 **NumPy / JAX / PyTorch / TensorFlow** 下加载，降低与现有训练栈（扩散、NeRF、单目重建）的胶水成本。
- **开放许可与可复现资产：** 模型 `.npz`、纹理与语义采样器 `.h5` 随仓发布，CI 覆盖 Linux / macOS / Windows；与「仅论文描述、权重申请制」的 HMR 模型形成对照。
- **与机器人感知链路的潜在接口：** 单目脸/头重建（如 [FaceAnything](../entities/paper-face-anything-4d-face-reconstruction.md)）或 telepresence 头可输出 GNM 参数，再驱动显示头或简化 rig；全身侧仍常用 [SAM 3D Body](./sam-3d-body.md) 等 HMR，二者粒度不同。若只需从图像估计头部朝向，可把 [HFHPE](./hfhpe.md) 作为轻量上游角度估计器；它输出 yaw/pitch/roll，不生成 3D 头网格或 GNM 参数。

## 核心原理

| 模块 | 路径 / 类 | 作用 |
|------|-----------|------|
| **形状模型核心** | `gnm_numpy.py` 等 | 由 latent 生成密集头脸网格（皮肤 + 眼/牙/舌） |
| **解耦参数** | Identity / Expression / Head Pose / Translation | 分别控制身份、表情 blendshape、颈眼姿态、全局位姿 |
| **语义采样** | `semantic_sampler.py` | `ExpressionSampler`、`IdentitySampler`：从语义标签采样参数 |
| **资产** | `data/versions/v3_0/` | v3.0 统计模型与纹理 |
| **可视化** | `visualization/`、`gnm_colab_viewer.py` | 渲染与 Colab 交互查看 |

```mermaid
flowchart LR
  subgraph params["解耦参数"]
    ID[Identity]
    EXP[Expression]
    POSE[Head Pose + 眼球]
    T[Translation]
  end
  GNM[GNM Head v3.0<br/>NumPy / JAX / PT / TF]
  params --> GNM
  GNM --> MESH[密集网格<br/>皮肤·眼·牙·舌]
  SEM[语义采样器<br/>happy / gender 等] -.-> params
  MESH --> DOWN[Avatar / 渲染 / 脸驱动 rig]
```

## 技术报告与 12 月更新

[7 月技术报告](https://arxiv.org/html/2607.23687v1)描述约 5,000 人、15 万扫描样本的采集，以及注册、局部统计基和线性混合蒙皮。共同面部区域的 15,000 个留出扫描上，平均 scan-to-mesh 是 GNM 0.748 mm、标准 FLAME 0.971 mm；该数字不是手机视频的逐帧重建误差。单视图合成对照另用约 7,000 个真值对应点，平均 1.683 对 2.172 mm，同样不能套给 Prediction。

固定版本发布接口为身份 253、表情 383（其中舌部 32 个系数）、4 个旋转关节和全局平移；32 不是 32 个离散舌头动作。报告表 1 列 31 个舌部基和总表情 382，并在 §3.7.2 另述舌部均值；读取资产时按发布 README 的接口，不用论文表手填数组。

12 月 17 日发布的 [GNM Prediction](./gnm-prediction.md) 是另一个可运行模块：从 RGB 推断 GNM 参数，并非头部统计模型直到 12 月才首次开源。

## 源码运行时序图

`google/GNM` 的核心可运行实现位于主仓子包 `gnm/shape/`（支持 NumPy / JAX / PyTorch / TensorFlow 后端），典型运行流程包括「远程加载权重资产 + 语义采样器解码参数 + 参数化网格前向蒙皮生成」：

```mermaid
sequenceDiagram
    autonumber
    actor User as 调用方脚本 / Notebook
    participant Cls as gnm_numpy.GNM (gnm_base.py / gnm_numpy.py)
    participant Loader as gnm_data_loader.py
    participant Sampler as semantic_sampler.py (ExpressionSampler / IdentitySampler)
    participant Core as gnm_xnp.GNM (gnm_xnp.py)

    User->>Cls: GNM.from_remote(version=V3, variant=HEAD)
    Cls->>Loader: load_model_from_remote() 下载并缓存 .npz 权重至 ~/.cache/gnm/models/
    Loader-->>Cls: 返回 model data_dict
    Cls->>Cls: _from_model_data(data_dict) 初始化基组、蒙皮权重与拓扑
    opt 使用语义标签采样参数
        User->>Sampler: ExpressionSampler() / IdentitySampler() 加载 .h5 CVAE 解码器
        User->>Sampler: sample_expression(Expression.HAPPY) / sample_identity(Gender, Ethnicity)
        Sampler-->>User: 返回 expression / identity 系数向量
    end
    User->>Core: gnm(identity, expression, rotations, translation)
    Core->>Core: _check_parameter_shapes() 校验并补全缺省零参数
    Core->>Core: vertex_positions_bind_pose(identity, expression) + joint_positions_bind_pose(identity)
    Core->>Core: compute_pose_correctives(rotations) 计算姿态修正偏移
    Core->>Core: vertex_positions_world(vertices, joints, rotations, translation) 执行 LBS 变换
    Core-->>User: 返回世界坐标密集网格顶点 ([..., V, 3])
```

核对源码路径（`google/GNM` branch `main`）：`README.md`、`gnm/shape/README.md`、`gnm/shape/gnm_base.py`、`gnm/shape/gnm_numpy.py`、`gnm/shape/gnm_xnp.py`、`gnm/shape/semantic_sampler.py`。

## 工程实践

1. **环境：** Python **3.13** 虚拟环境；`git clone` 后 `cd gnm/gnm/shape`，按需求 `pip install -e ".[pytorch]"` 等（见 [官方 README](https://github.com/google/GNM/tree/main/gnm/shape)）。
2. **入门：** 运行 `demos/` 下 notebook；用 `gnm_colab_viewer.py` 快速查看随机/语义采样结果。
3. **与感知模型对接：** 若上游网络回归 GNM 参数，需对齐 **v3.0 参数化约定** 与相机投影（`fitting_utils/`、`visualization/` 提供优化与投影辅助）。
4. **生态演进：** 感知套件已发布，尚未见官方全身 GNM 权重。v3 示例用于理解网格生成；12 月的 Prediction 示例用 v4。

## 局限与风险

- **首期仅 Head：** 截至入库日 **无官方全身 GNM 权重**；全身运动仍依赖 SMPL/MHR 等其它模型，跨模型对齐需自行处理。
- **引用与论文：** Head 报告已公开；Prediction 的独立报告仍待发布。
- **非物理仿真器：** 输出为 **运动学统计网格**，不含接触、肌肉或生物力学；驱动实体机器人头需额外机械限位与执行器映射。
- **与 HMR 分工：** GNM Head 是 **生成式先验模型**；单张 RGB 推理仍需配合拟合/学习式回归（对比 [SAM 3D Body](./sam-3d-body.md) 的端到端 HMR）。

## 关联页面

- [SAM 3D Body](./sam-3d-body.md) — 全身 MHR 网格恢复，与头脸专用 3DMM 互补
- [HFHPE](./hfhpe.md) — 从头部图像 crop 估计全角 yaw/pitch/roll；与 GNM 的参数化网格生成分工不同
- [FaceAnything（4D 脸重建）](./paper-face-anything-4d-face-reconstruction.md) — 单目视频 4D 脸管线，上游可用 MediaPipe 等采样
- [SHELLS](./paper-shells-layered-surface-sampling.md) — 多视角前馈注册稠密语义网格；论文展示可作快速建 3DMM 的上游
- [WiLoR](../methods/wilor.md) — 手部精细 MANO 估计，与头脸模型常并联
- [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md) — 人体感知 → 机器人参考运动总览
- [Visual 3D Reconstruction · 视觉三维重建流程](../methods/visual-3d-reconstruction.md)：可作为单目或四维人脸视觉三维重建管线的参数化头脸先验模型，提供解耦的身份与表情网格表示。

## 参考来源

- [GNM Head 技术报告通读归档](../../sources/papers/gnm_head_arxiv_2607_23687.md)

- [GNM 仓库归档](../../sources/repos/gnm.md)
- [GNM GitHub](https://github.com/google/GNM)
- [GNM Head 子包 README](https://github.com/google/GNM/tree/main/gnm/shape)

## 推荐继续阅读

- [GNM 主 README](https://github.com/google/GNM/blob/main/README.md) — 生态路线图与包索引

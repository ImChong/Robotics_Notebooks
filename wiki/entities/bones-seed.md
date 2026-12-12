---
type: entity
project_id: bones-seed
project: https://bones.studio/datasets/seed
dataset: https://huggingface.co/datasets/bones-studio/seed
tags: [dataset, humanoid, mocap, whole-body-control, human-motion, language-conditioned]
status: complete
updated: 2026-11-18
related:
  - ../comparisons/humanoid-reference-motion-datasets.md
  - ./lafan1-dataset.md
  - ./dataset-bfm-lafan.md
  - ../concepts/behavior-foundation-model.md
sources:
  - ../../sources/datasets/bones-seed.md
  - ../../sources/sites/bones-studio-seed.md
summary: "BONES-SEED 是 Bones Studio 的人形研究动作捕捉数据集：约 142,220 条片段、288 小时，带语言与时序标注，提供 SOMA 与 G1 兼容表示；Hugging Face 访问需接受许可并申请。"
original:
  - ../../sources/datasets/bones-seed.md
---

# BONES-SEED：日常具身动作数据集

## 一句话定义

BONES-SEED 是面向人形机器人研究的动作捕捉库，提供日常行为、全身动作、语言描述与 SOMA / Unitree G1 兼容轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BONES-SEED | Skeletal Everyday Embodiment Dataset | 人形具身研究的带注释骨架动作数据集 |
| MoCap | Motion Capture | 记录身体运动并生成骨架序列的动作捕捉 |
| SOMA | Unifying Parametric Human Body Models | 用统一人体拓扑与骨架规范承接不同参数化人体模型的框架 |
| G1 | Unitree G1 Humanoid | 数据集提供兼容 G1 MuJoCo 的关节轨迹 |
| BVH | Biovision Hierarchy | SOMA 动作序列使用的骨架层级与运动格式 |

## 为什么重要

BONES-SEED 组合了动作捕捉、自然语言描述、时间分段和机器人格式轨迹，可支持动作检索、语言条件生成、模仿学习与策略训练。相较 [LaFAN1](./lafan1-dataset.md) 的小规模 BVH 基准，它强调动作规模、语义标注和机器人兼容表示；训练价值仍取决于动力学可行性与任务定义。

## 数据集速查

| 项 | 官方数据卡口径 |
|----|----------------|
| 动作数量 | 142,220（71,132 原始 + 71,088 镜像） |
| 总时长 | 约 288 小时（120 fps） |
| 表演者 | 522 人，年龄 17–71 岁 |
| 动作类别 | 8 大类、20 细类，含行走、交流、物体交互、舞蹈、日常活动、运动和特技 |
| 动作表示 | SOMA Uniform、SOMA Proportional、Unitree G1 MuJoCo 兼容 CSV |
| 标注 | 每段最多 6 条自然语言描述、时间分段及骨架元数据 |

## 工程实践

- 先用 Parquet / CSV 元数据按类别、描述和表演者属性筛选，再下载动作。
- Uniform 适合跨片段比较，Proportional 保留表演者比例，G1 CSV 是已重定向关节轨迹；训练前检查关节顺序、限位、速度和接触。
- Hugging Face 要求申请者提交姓名、机构和用途等信息并确认许可资格。使用前阅读[许可全文](https://bones.studio/info/seed-license)并核对当前数据卡。
- 数据许可不自动决定模型、衍生动作及商业使用的许可边界。

## 核心原理与架构图

```mermaid
flowchart LR
  MoCap["动捕采集（522 人，142,220 条片段，约 288 小时 @ 120 fps）"] --> Ann["多维标注（最多 6 条自然语言描述 / 时间分段 / 骨架元数据）"]
  Ann --> Rep1["SOMA Uniform / Proportional"]
  Ann --> Rep2["Unitree G1 MuJoCo 兼容 CSV"]
  Meta["Parquet / CSV 元数据筛选（按类别、描述与属性）"] --> Access["Hugging Face 申请与许可核对"]
  Rep1 --> Access
  Rep2 --> Access
  Access --> Use["动作检索 / 语言条件生成 / 模仿学习（训练前核查动力学与接触）"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "可视化/转换入口 (tools/demo_soma_vis.py)"
    participant IO as "动作读取 (soma/io.py)"
    participant Layer as "SOMALayer (soma/body/soma.py)"
    participant Fit as "骨架对齐 (soma/geometry/skeleton_transfer.py)"
    participant LBS as "蒙皮求解 (soma/geometry/lbs.py / lbs_warp.py)"
    participant Render as "渲染输出 (tools/vis_pyrender.py)"

    CLI->>Layer: "初始化 SOMALayer(data_root, lod, identity_model_type, mode)"
    Layer->>IO: "加载 assets/SOMA_template_rig.usda 与 SOMA_neutral.npz"
    CLI->>Layer: "reference_model.load_motion(motion_file)"
    Layer->>IO: "load_soma_animation() 解析 pose / root_trans / fps"
    CLI->>Layer: "prepare_identity(coeffs, scale_params, repose_to_bind_pose)"
    Layer->>Fit: "identity_model(...) -> skeleton_transfer.fit(rest_shape) 求解绑定变换"
    loop 按 pose_batch_size 分批前向
        CLI->>Layer: "model.pose(pose_b, transl_b, apply_correctives)"
        Layer->>LBS: "前向运动学与 LBS / Warp 蒙皮求解"
        LBS-->>CLI: "返回 SOMAPoseOutput(vertices, joints, transforms)"
    end
    CLI->>Render: "MeshRenderer 逐帧渲染并保存 MP4 / GIF"
```

以上时序图基于上游格式仓库 `NVlabs/SOMA-X`（`main` 分支）中的 `tools/demo_soma_vis.py`、`soma/body/soma.py`、`soma/io.py`、`soma/geometry/skeleton_transfer.py` 与 `tools/vis_pyrender.py`，展示 SOMA 格式动作的加载与蒙皮前向流程；BONES-SEED 数据集本体托管于受门控的 `bones-studio/seed`，`SOMA-X` 仓库内不含 BONES-SEED 数据下载或 Unitree G1 CSV 重放训练脚本。

## 局限与风险

- 高质量动捕不自动等于物理可执行的机器人轨迹，仍需验证重定向、接触、平衡和执行器能力。
- 数据含表演者动作及元数据，使用需遵循许可和隐私约束。
- HF 数据卡可见不代表无条件下载或再分发；本页通读核查仅覆盖发布方的公开说明，不代表已检查门控动作文件。

## 关联页面

- [人形参考运动与操作数据集选型](../comparisons/humanoid-reference-motion-datasets.md)
- [LaFAN1 数据集](./lafan1-dataset.md)
- [BFM LAFAN 数据索引](./dataset-bfm-lafan.md)
- [行为基础模型](../concepts/behavior-foundation-model.md)
- [GMR: 通用动作重定向](../methods/motion-retargeting-gmr.md) — SOMA/人体动作到机器人仍需骨架映射与关节限位核对，G1 兼容表示不自动保证动力学可行。
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — 语言与时序标注可供运动示范学习参考，训练前仍须筛查接触与平衡。

## 参考来源

- [BONES-SEED 数据集归档](../../sources/datasets/bones-seed.md)
- [Bones Studio 官方项目页](../../sources/sites/bones-studio-seed.md)
- [Hugging Face 数据卡](https://huggingface.co/datasets/bones-studio/seed)
- [NVIDIA SOMA-X 官方仓库](https://github.com/NVlabs/SOMA-X)

## 推荐继续阅读

- [BONES-SEED 官方数据页](https://bones.studio/datasets/seed)
- [Hugging Face 数据集](https://huggingface.co/datasets/bones-studio/seed)
- [BONES-SEED 许可全文](https://bones.studio/info/seed-license)
- [NVIDIA SOMA-X](https://github.com/NVlabs/SOMA-X)

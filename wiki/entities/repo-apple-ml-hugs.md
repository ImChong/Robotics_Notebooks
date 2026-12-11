---
type: entity
status: complete
project_id: repo-apple-ml-hugs
updated: 2026-12-11
tags:
- repo
- github
summary: apple-aiml-research/ml-hugs 的仓库级技术档案；HUGS (CVPR 2024) 官方实现，基于 3D Gaussian Splatting 与 SMPL 先验从单目视频联合重建场景与可驱动人体。
code: https://github.com/apple-aiml-research/ml-hugs
repository_owner: apple-aiml-research
original:
- ../../sources/repos/repo-apple-ml-hugs.md
sources:
- ../../sources/repos/repo-apple-ml-hugs.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# ml-hugs 仓库详情 | apple-aiml-research/ml-hugs

## 一句话定义

`apple-aiml-research/ml-hugs` 是 CVPR 2024 论文《HUGS: Human Gaussian Splats》的官方参考实现，通过 3D 高斯溅射与 SMPL 人体先验从单目视频中联合优化静态背景与可新姿态驱动的人体三维表示。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| HUGS | Human Gaussian Splats | 本文提出的将人体与场景统一表示为 3D 高斯核的重建框架 |
| 3DGS | 3D Gaussian Splatting | 显式三维高斯溅射渲染管线，支持实时可微光栅化渲染 |
| SMPL | Skinned Multi-Person Linear Model | 参数化人体网格与线性混合蒙皮先验模型，用于人体高斯初始化与驱动 |
| LBS | Linear Blend Skinning | 线性混合蒙皮，将规范空间的人体高斯核变换到目标姿态 |

## 为什么重要

在机器人仿真资产构建、人机交互场景重建与数字人驱动任务中，传统 NeRF 方案训练与渲染速度较慢且难以将前景动态人体与静态环境解耦。`ml-hugs` 将 Triplane+MLP 特征建模与 3DGS 结合，在单一管线内支持 `human`、`scene` 与 `human_scene` 三种训练模式，为单目动态人体-场景分离重建提供了可直接复用的官方基准。

## 核心机制与资料入口

基于 `main.py`、`hugs/cfg/config.py`、`hugs/trainer/gs_trainer.py` 与 `hugs/losses/loss.py`，项目核心组成如下：
1. **配置与模式划分**：`hugs/cfg/config.py` 定义了 `cfg.mode`（`human`、`human_scene`、`scene`），发布配置位于 `cfg_files/release/neuman/`，支持通过命令行覆写 `dataset.seq` 等参数。
2. **人体与场景高斯建模**：`GaussianTrainer` 在 `human`/`human_scene` 模式下根据 `cfg.human.name` 实例化 `HUGS_TRIMLP`（基于三平面特征与 MLP 预测几何/外观偏移与蒙皮权重）或 `HUGS_WO_TRIMLP`，并与背景模型 `SceneGS` 联合渲染（`render_human_scene`）。
3. **数据集与损失函数**：`NeumanDataset`（`hugs/datasets/neuman.py`）负责加载 NeuMan 图像、相机位姿、掩码、SMPL 参数及 AMASS（SFU/MPI_mosh）新动作序列；`HumanSceneLoss` 组合 L1、SSIM、LPIPS 感知损失与 Patch 采样器，对人体与背景区域施加掩码分离监督。

### 项目流程

```mermaid
flowchart LR
    Input["单目视频 + SMPL 参数 (NeuMan / AMASS)"] --> Cfg["OmegaConf 配置 (hugs_human_scene.yaml)"]
    Cfg --> Main["主入口 main.py"]
    Main --> Trainer["GaussianTrainer (gs_trainer.py)"]
    Trainer --> Human["人体高斯 (HUGS_TRIMLP / LBS)"]
    Trainer --> Scene["场景高斯 (SceneGS)"]
    Human --> Render["联合光栅化 render_human_scene"]
    Scene --> Render
    Render --> Loss["HumanSceneLoss (L1 + SSIM + LPIPS)"]
    Render --> Eval["validate / animate / render_canonical"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "命令行 (main.py / scripts/evaluate.py)"
    participant Cfg as "配置系统 (OmegaConf / config.py)"
    participant Trainer as "训练器 (GaussianTrainer)"
    participant Data as "数据加载 (NeumanDataset)"
    participant Model as "模型与渲染 (HUGS_TRIMLP / SceneGS)"

    CLI->>Cfg: "加载 --cfg_file 并合并命令行参数"
    CLI->>Trainer: "初始化 GaussianTrainer(cfg)"
    Trainer->>Data: "构造 train / val / anim 数据集并读取 SMPL 参数"
    Trainer->>Model: "初始化 HUGS_TRIMLP 与 SceneGS 高斯核"
    alt "训练模式 (not cfg.eval)"
        Trainer->>Model: "trainer.train() 联合优化高斯参数并保存 ckpt"
    end
    Trainer->>Model: "trainer.validate() 渲染验证集并计算 PSNR/SSIM/LPIPS"
    Trainer->>Model: "trainer.animate() 与 render_canonical() 输出新姿态动画"
    CLI-->>CLI: "写出 results_train.json 或 results_eval.json"
```

图依据：基于提交 `86ebe55` 下的 `main.py`、`scripts/evaluate.py`、`hugs/trainer/gs_trainer.py` 与 `hugs/datasets/neuman.py` 整理。

## 工程实践

- **系统与环境依赖**：README 标注在 Ubuntu 22.04.3 + CUDA 11.7 GPU 上测试，通过 `source scripts/conda_setup.sh` 配置环境，并需安装 `pytorch3d`、`smplx==0.1.28`、`open3d==0.18.0`、`libigl==2.5.0` 等包（需配合 `--recursive` 克隆子模块）。
- **外部资产准备**：须手工注册下载 SMPL v1.1.0（放置于 `./data/smpl/SMPL_NEUTRAL.pkl` 与 `smpl_uv.obj`），可通过 `scripts/prepare_data_models.sh` 获取 NeuMan 数据与预训练权重，若需新动作驱动则还需下载 AMASS 子集（SFU 与 MPI_mosh）。
- **常用运行命令**：联合训练可执行 `python main.py --cfg_file cfg_files/release/neuman/hugs_human_scene.yaml dataset.seq=lab`，离线评估可运行 `python scripts/evaluate.py -o <output_dir>` 读取 `config_train.yaml` 与末轮保存的人类/场景 checkpoint。

## 局限

- 本页是对固定提交 `86ebe5522a384fc553f07f090b63a76dd4af8d33` 的静态源码与文档核对，未配置 CUDA 环境、下载 SMPL/NeuMan 资产或运行训练与渲染验证。
- README 明确提示渲染与训练存在固有随机性，即使固定随机种子，复现指标也可能与论文报告值存在轻微差异；当前 `get_train_dataset` 代码主要围绕 `neuman` 数据集展开。
- 仓库采用 Apple 自定义 `LICENSE`（GitHub 识别为 `NOASSERTION`），且部分损失与工具模块衍生自 Inria 3DGS 非商用许可代码，商用前须逐项核查全部上游许可证。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/apple-aiml-research/ml-hugs)
- [核对的 README](https://github.com/apple-aiml-research/ml-hugs/blob/86ebe5522a384fc553f07f090b63a76dd4af8d33/README.md)
- [训练入口 main.py](https://github.com/apple-aiml-research/ml-hugs/blob/86ebe5522a384fc553f07f090b63a76dd4af8d33/main.py)
- [训练器实现 gs_trainer.py](https://github.com/apple-aiml-research/ml-hugs/blob/86ebe5522a384fc553f07f090b63a76dd4af8d33/hugs/trainer/gs_trainer.py)
- [档案与版本信息](../../sources/repos/repo-apple-ml-hugs.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

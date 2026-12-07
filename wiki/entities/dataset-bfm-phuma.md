---
type: entity
tags: [dataset, bfm, behavior-foundation-model, human-motion, humanoid-locomotion, unitree-g1, physisink, awesome-bfm-papers]
status: complete
updated: 2026-12-07
summary: "DAVIAN/KAIST 物理可信人形 locomotion 集：PhySINK 重定向后的 G1/H1-2 轨迹约 73 h；Hugging Face 一键下载，ProtoMotions 原生支持，真机 G1 tracking 优于 AMASS 同管线。"
related:
  - ../concepts/behavior-foundation-model.md
  - ../overview/bfm-41-papers-technology-map.md
  - ./unitree-g1.md
  - ./protomotions.md
  - ./amass.md
  - ../methods/motion-retargeting-gmr.md
  - ../comparisons/humanoid-reference-motion-datasets.md
  - ./paper-humantracker.md
  - ./paper-sonic-transfer.md
sources:
  - ../../sources/repos/phuma.md
  - ../../sources/papers/bfm_awesome_dataset_phuma_arxiv_2510_26236.md
  - ../../sources/papers/bfm_awesome_41_catalog.md
  - ../../sources/blogs/wechat_embodied_ai_lab_bfm_41_papers_survey.md
  - ../../sources/papers/sonic_transfer_frozen_wbc_codec_lora.md
original:
  - ../../sources/repos/phuma.md
---

# PHUMA（Physically Reliable Humanoid Locomotion Dataset）

## 一句话定义

**PHUMA**（Lee et al., arXiv:[2510.26236](https://arxiv.org/abs/2510.26236)，2025）是 DAVIAN Robotics / KAIST AI 发布的 **物理可信人形 locomotion 数据集**：经 **physics-aware curation** 与 **PhySINK 物理约束重定向**，将 Motion-X / Humanoid-X 等大规模人体动作清洗并映射到 **Unitree G1** 与 **Unitree H1-2**，公开约 **76k clips · 73 h** 的 **机器人关节轨迹**，可直接用于 motion tracking 训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PHUMA | Physically Reliable HUMAnoid locomotion dataset | 物理可信人形运动数据集 |
| PhySINK | Physics-constrained SINK retargeting | 物理约束重定向方法（相对 GMR/Mink 更稳足端接触） |
| BFM | Behavior Foundation Model | 大规模行为数据预训练的可复用全身行为先验 |
| G1 | Unitree G1 Humanoid | 宇树教育科研人形实验平台 |
| SMPL-X | SMPL eXpressive | 带手与面部的扩展 SMPL 人体模型 |
| WBT | Whole-Body Tracking | 全身关节/根轨迹跟踪类 RL 任务 |
| HF | Hugging Face | 托管数据集与模型的开源平台 |

## 为什么重要

- **「已重定向好」的宇树数据**：与 [AMASS](./amass.md)（仅 SMPL 人体）不同，PHUMA 提供 **`download_phuma.sh` 即可获取的 G1/H1-2 `dof_pos` 参考**，显著降低从零跑 GMR 的工程成本。
- **物理可信策展**：过滤 floating、穿透、脚滑等大规模视频/MoCap 常见伪影；默认阈值保留跳跃等腾空相位，可按 `--foot_contact_threshold` 收紧（仅行走场景）。
- **评测与生态**：论文报告 G1 **零样本 sim2real** tracking 优于 AMASS；[ProtoMotions](./protomotions.md) 已原生支持；[LIMMT](../methods/limmt-gqs-motion-curation.md)、Humanoid-GPT 等将其与 AMASS 并列实验。[SONIC-Transfer](./paper-sonic-transfer.md) 把 PHUMA 的 1,931-clip 分层样本当作 **OOD 停止闸**（冻结 GEAR-SONIC → X2；作者协议下的 97.0% 数字未复现，只做内部对比）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 规模 | **76k** clips · **73 h**（awesome-bfm 与论文一致） |
| 机器人 | **Unitree G1**、**H1-2**（预构建轨迹） |
| 管线 | Curation（SMPL-X→69D）→ PhySINK shape/motion adaptation |
| 代码 | <https://github.com/davian-robotics/PHUMA> |
| 数据 | <https://huggingface.co/datasets/DAVIAN-Robotics/PHUMA> |
| Split | `phuma_train.txt` / `phuma_test.txt` / `unseen_video.txt` |

## 流程总览

```mermaid
flowchart LR
  src[Motion-X / Humanoid-X 等人体源]
  cur[Physics-aware curation]
  phys[PhySINK 重定向]
  out[G1 / H1-2 参考轨迹]
  rl[MaskedMimic / BeyondMimic 等 tracking]
  real[Unitree G1 真机]
  src --> cur --> phys --> out --> rl --> real
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 数据准备调用者
  participant B as preprocess_smplx_folder.py
  participant D as SMPL-X 模型
  participant O as 输出目录
  U->>B: 指定输入目录和筛选参数
  B->>D: 加载模型并读取脚部顶点配置
  loop 每条动作文件
    B->>D: 从姿态参数逐帧求关节与顶点
    D->>B: 返回几何以估计地面和足部接触
    B->>B: 切窗并按接触、jerk 等条件过滤
    B->>O: 写出通过条件的 NPY 片段
  end
```

图展示 PHUMA 官方源码发布的 SMPL-X 数据质检入口。公开的机器人动作数据也可按 README 直接下载。

> 核对依据（2026-12-07，静态阅读）：[`davian-robotics/PHUMA@2faf15b5`](https://github.com/davian-robotics/PHUMA/tree/2faf15b52a3498bfcc3352ecb443dc0b5cd642ac) 的 [`download_phuma.sh`](https://github.com/davian-robotics/PHUMA/blob/2faf15b52a3498bfcc3352ecb443dc0b5cd642ac/download_phuma.sh)、[`src/curation/preprocess_smplx.py`](https://github.com/davian-robotics/PHUMA/blob/2faf15b52a3498bfcc3352ecb443dc0b5cd642ac/src/curation/preprocess_smplx.py)、[`src/curation/preprocess_smplx_folder.py`](https://github.com/davian-robotics/PHUMA/blob/2faf15b52a3498bfcc3352ecb443dc0b5cd642ac/src/curation/preprocess_smplx_folder.py)。

## 工程实践

- **一键拉取与 ProtoMotions 接入**：通过官方 `download_phuma.sh` 获取 G1/H1-2 的 `dof_pos` 轨迹，在 [ProtoMotions](./protomotions.md) 中可直接作为 motion tracking 参考库加载，省去自建 SMPL→G1 重定向管线。
- **接触阈值调优**：默认 curation 为保留跳跃等动态动作，可能残留轻微漂浮或穿透；若仅训练严格平地行走，可调高 `foot_contact_threshold` 过滤。

## 常见误区或局限

- **不是原始人体 MoCap 发布包**：Train/Test split 的 **人体姿态因许可无法全量公开**（FAQ）；消费侧应使用 **已重定向机器人轨迹** 或自建 curation 管线。
- **locomotion 为主**：与 [OMOMO](./omomo-dataset.md) 的 HOI 操纵、与 [Humanoid Everyday](./humanoid-everyday-dataset.md) 的真机操作 **任务域不同**。
- **轻微伪影权衡**：默认 curation 为保留跳跃等动作，可能残留少量穿透/漂浮；严格行走可调高 `foot_contact_threshold`。

## 与其他页面的关系

- **人体源对照**：[AMASS](./amass.md)、[dataset-bfm-humanoid-x](./dataset-bfm-humanoid-x.md)
- **重定向对照**：[GMR](../methods/motion-retargeting-gmr.md)（论文定性对比 PhySINK vs GMR 高矮被试伪影）
- **BFM 索引**：[bfm-41-papers-technology-map](../overview/bfm-41-papers-technology-map.md)
- **五集选型**：[humanoid-reference-motion-datasets](../comparisons/humanoid-reference-motion-datasets.md)
- **评测集对照**：[HumanTracker](./paper-humantracker.md) 在规模表里把 PHUMA（73 h，无类别/无文本）与自家 153 h 四族+文本对齐——PHUMA 仍是训练源，HumanTracker 是诊断评测（数据待发布）
- **OOD 停止闸**：[SONIC-Transfer](./paper-sonic-transfer.md) 用分层 1,931-clip PHUMA 切片做冻结平台迁移的 OOD 选 checkpoint 信号

## 参考来源

- [PHUMA 仓库归档](../../sources/repos/phuma.md)
- [bfm_awesome_dataset_phuma](../../sources/papers/bfm_awesome_dataset_phuma_arxiv_2510_26236.md)
- Lee et al., *PHUMA: Physically Reliable Humanoid Locomotion Dataset*, arXiv:2510.26236
- GitHub：<https://github.com/davian-robotics/PHUMA>

## 关联页面

- [Unitree G1](./unitree-g1.md)
- [ProtoMotions](./protomotions.md)
- [AMASS](./amass.md)
- [Motion Retargeting](../concepts/motion-retargeting.md)
- [LIMMT（GQS 策展）](../methods/limmt-gqs-motion-curation.md)
- [HumanTracker](./paper-humantracker.md)
- [SONIC-Transfer](./paper-sonic-transfer.md)

## 推荐继续阅读

- [PHUMA 项目页](https://davian-robotics.github.io/PHUMA/) — PhySINK vs GMR 视频对比与 sim2real 表
- [ProtoMotions PHUMA 准备指南](https://github.com/NVlabs/ProtoMotions/blob/main/docs/source/getting_started/phuma_preparation.rst)

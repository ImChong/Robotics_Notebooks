---
type: overview
tags: [overview, survey, vla, wam, locomotion, manipulation, planning, technology-map]
status: complete
updated: 2026-12-22
related:
  - ../entities/paper-vla-adapter.md
  - ../entities/paper-fast-wam.md
  - ../entities/paper-openvla.md
  - ../methods/vla.md
  - ../concepts/world-action-models.md
original:
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
  - ../../sources/papers/octo_arxiv_2405_12213.md
  - ../../sources/papers/pi0_arxiv_2410_24164.md
  - ../../sources/papers/pi05_reading_arxiv_2504_16054.md
  - ../../sources/papers/shenlan_wm_survey_05_villa-x.md
  - ../../sources/papers/gr00t_n1_arxiv_2503_14734.md
  - ../../sources/papers/greenvla_arxiv_2602_00919.md
  - ../../sources/blogs/gemini_robotics_25_general_dexterity.md
  - ../../sources/repos/next500-inbound-health-20261212-136.md
  - ../../sources/papers/vla-adapter_arxiv_2509_09372.md
  - ../../sources/papers/dreamzero_arxiv_2602_15922.md
  - ../../sources/papers/vjepa2_arxiv_2506_09985_full_reading_2026_11_15.md
  - ../../sources/papers/health-next200-133-tempowam.md
  - ../../sources/papers/fast-wam_arxiv_2603_16666.md
  - ../../sources/repos/amp_for_hardware.md
  - ../../sources/repos/openwbt.md
  - ../../sources/papers/rma_arxiv_2107_04034.md
  - ../../sources/papers/diffusion_policy_arxiv_2303_04137.md
  - ../../sources/papers/rdt_1b_arxiv_2410_07864.md
  - ../../sources/papers/graspvla_arxiv_2505_03233.md
  - ../../sources/papers/embodiedbrain_arxiv_2510_20578.md
  - ../../sources/papers/tactile_vla_arxiv_2507_09160.md
  - ../../sources/papers/ace-ego-0_arxiv_2606_17200.md
  - ../../sources/papers/lingbot_vla_arxiv_2601_18692.md
  - ../../sources/blogs/dexmal_dm05.md
  - ../../sources/papers/next500-20261212-rank-301.md
  - ../../sources/papers/motus_arxiv_2512_13030.md
  - ../../sources/papers/sun_awesome_wm_2501_01895_enerverse-envisioning-embodied-future-sp.md
  - ../../sources/papers/memorywam_arxiv_2606_20562.md
  - ../../sources/papers/last500-inbound-health-20261212-223.md
  - ../../sources/repos/letools-learning.md
  - ../../sources/papers/humantracker_arxiv_2608_13555.md
  - ../../sources/papers/limmt_arxiv_2606_06953.md
  - ../../sources/repos/awesome-legged-locomotion-learning.md
  - ../../sources/repos/awesome_physical_ai_natnew_readme_reading_pa7k2.md
  - ../../sources/repos/final331-20261212-91.md
sources:
  - ../../sources/papers/openvla_reading_arxiv_2406_09246.md
  - ../../sources/papers/octo_arxiv_2405_12213.md
  - ../../sources/papers/pi0_arxiv_2410_24164.md
  - ../../sources/papers/pi05_reading_arxiv_2504_16054.md
  - ../../sources/papers/shenlan_wm_survey_05_villa-x.md
  - ../../sources/papers/gr00t_n1_arxiv_2503_14734.md
  - ../../sources/papers/greenvla_arxiv_2602_00919.md
  - ../../sources/blogs/gemini_robotics_25_general_dexterity.md
  - ../../sources/repos/next500-inbound-health-20261212-136.md
  - ../../sources/papers/vla-adapter_arxiv_2509_09372.md
  - ../../sources/papers/dreamzero_arxiv_2602_15922.md
  - ../../sources/papers/vjepa2_arxiv_2506_09985_full_reading_2026_11_15.md
  - ../../sources/papers/health-next200-133-tempowam.md
  - ../../sources/papers/fast-wam_arxiv_2603_16666.md
  - ../../sources/repos/amp_for_hardware.md
  - ../../sources/repos/openwbt.md
  - ../../sources/papers/rma_arxiv_2107_04034.md
  - ../../sources/papers/diffusion_policy_arxiv_2303_04137.md
  - ../../sources/papers/rdt_1b_arxiv_2410_07864.md
  - ../../sources/papers/graspvla_arxiv_2505_03233.md
  - ../../sources/papers/embodiedbrain_arxiv_2510_20578.md
  - ../../sources/papers/tactile_vla_arxiv_2507_09160.md
  - ../../sources/papers/ace-ego-0_arxiv_2606_17200.md
  - ../../sources/papers/lingbot_vla_arxiv_2601_18692.md
  - ../../sources/blogs/dexmal_dm05.md
  - ../../sources/papers/next500-20261212-rank-301.md
  - ../../sources/papers/motus_arxiv_2512_13030.md
  - ../../sources/papers/sun_awesome_wm_2501_01895_enerverse-envisioning-embodied-future-sp.md
  - ../../sources/papers/memorywam_arxiv_2606_20562.md
  - ../../sources/papers/last500-inbound-health-20261212-223.md
  - ../../sources/repos/letools-learning.md
  - ../../sources/papers/humantracker_arxiv_2608_13555.md
  - ../../sources/papers/limmt_arxiv_2606_06953.md
  - ../../sources/repos/awesome-legged-locomotion-learning.md
  - ../../sources/repos/awesome_physical_ai_natnew_readme_reading_pa7k2.md
  - ../../sources/repos/final331-20261212-91.md
  - ../../sources/blogs/wechat_robot_engineer_embodied_frontier_algorithms_2026-09-23.md
summary: "按六条路线索引 36 个论文、项目与资源入口。各行链接一手记录，并区分模型能力、软件发布与训练数据可得性。"
---

# 具身智能前沿算法：六路线阅读坐标

> **本页定位**：为 [机器人研发工程师 · 前沿算法盘点](https://mp.weixin.qq.com/s/JtoOU_ncZz5SEikmsZB3Xg)（2026-09-23）提供按 **VLA → WAM → 足式 → 操作 → 规划 → 触觉** 组织的阅读坐标。

## 一句话定义

用任务要解决的瓶颈选研究入口。视觉语言动作策略决定下一步动作，世界模型可以提供预测，足式控制和触觉反馈则直接关系到动作能否落地。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作端到端策略 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| RL | Reinforcement Learning | 强化学习（足式控制常用） |
| DoF | Degrees of Freedom | 自由度 |

## 为什么重要

论文、可运行项目和资源目录承担的角色不同。例如 LIMMT 研究如何选择动作数据，RMA 解决运动时如何适应环境变化。要区分数据选择和在线适应带来的收益，需要分别固定控制器与训练数据。

## 流程总览

```mermaid
flowchart TB
  subgraph VLA["VLA 基座"]
    OV[OpenVLA / Octo / π]
    AD[VLA-Adapter]
    LB[LingBot-VLA]
  end
  subgraph WAM["世界动作模型"]
    FW[Fast-WAM]
    MW[MemoryWAM]
    TW[TempoWAM 执行层]
  end
  subgraph LOW["低层与操作"]
    DP[Diffusion Policy]
    DX[Dexora 36-DoF]
  end
  subgraph PLAN["规划"]
    EB[EmbodiedBrain]
  end
  VLA --> DEPLOY[可部署具身系统]
  WAM --> DEPLOY
  LOW --> DEPLOY
  PLAN --> DEPLOY
```

## 分组索引

表格保留早期清单的分组和发布状态，供回查历史。右栏按模型版本或具体项目补入一手资料。Gemini Robotics 和 Dexmal 分别以已有完整记录的 2.5 和 DM0.5 为例，不能据此倒推早期版本的能力。

### VLA

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| OpenVLA | [openvla](../entities/paper-openvla.md) | 已开源 · [依据](../../sources/papers/openvla_reading_arxiv_2406_09246.md) |
| Octo | [paper-octo](../entities/paper-octo.md) | 已开源 · [依据](../../sources/papers/octo_arxiv_2405_12213.md) |
| π-0 | [paper-pi0](../entities/paper-pi0.md) | 已开源 · [依据](../../sources/papers/pi0_arxiv_2410_24164.md) |
| π-0.5 | [paper-pi05-open-world-vla](../entities/paper-pi05-open-world-vla.md) | 已开源 · [依据](../../sources/papers/pi05_reading_arxiv_2504_16054.md) |
| villa-X | [paper-shenlan-wm-05-villa-x](../entities/paper-shenlan-wm-05-villa-x.md) | 部分开源 · [依据](../../sources/papers/shenlan_wm_survey_05_villa-x.md) |
| GR00T N1 | [isaac-gr00t](../entities/isaac-gr00t.md) | 已开源 · [依据](../../sources/papers/gr00t_n1_arxiv_2503_14734.md) |
| Green-VLA | [paper-greenvla-staged-vla-humanoid](../entities/paper-greenvla-staged-vla-humanoid.md) | 部分开源 · [依据](../../sources/papers/greenvla_arxiv_2602_00919.md) |
| Gemini Robotics 2.5（原条目为 2） | [gemini-robotics](../entities/gemini-robotics.md) | 未开源 · [依据](../../sources/blogs/gemini_robotics_25_general_dexterity.md) |
| XR-1 | [cn-os-xr-1](../entities/cn-os-xr-1.md) | 已开源 · [依据](../../sources/repos/next500-inbound-health-20261212-136.md) |
| VLA-Adapter | [paper-vla-adapter](../entities/paper-vla-adapter.md) | 已开源 · [依据](../../sources/papers/vla-adapter_arxiv_2509_09372.md) |

### WAM

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| DreamZero | [paper-notebook-dreamzero-world-action-models-are-zero-shot-poli](../entities/paper-notebook-dreamzero-world-action-models-are-zero-shot-poli.md) | 已开源 · [依据](../../sources/papers/dreamzero_arxiv_2602_15922.md) |
| JEPA / V-JEPA 2 | [paper-vjepa2](../entities/paper-vjepa2.md) | 已开源 · [依据](../../sources/papers/vjepa2_arxiv_2506_09985_full_reading_2026_11_15.md) |
| TempoWAM | [paper-tempowam](../entities/paper-tempowam.md) | 待发布 · [依据](../../sources/papers/health-next200-133-tempowam.md) |
| Fast-WAM | [paper-fast-wam](../entities/paper-fast-wam.md) | 已开源 · [依据](../../sources/papers/fast-wam_arxiv_2603_16666.md) |

### Legged

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| AMP | [amp-for-hardware](../entities/amp-for-hardware.md) | 已开源 · [依据](../../sources/repos/amp_for_hardware.md) |
| OpenWBT | [cn-os-openwbt](../entities/cn-os-openwbt.md) | 已开源 · [依据](../../sources/repos/openwbt.md) |
| RMA | [paper-rma-rapid-motor-adaptation](../entities/paper-rma-rapid-motor-adaptation.md) | 已开源 · [依据](../../sources/papers/rma_arxiv_2107_04034.md) |

### Manipulation

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| Diffusion Policy | [paper-diffusion-policy](../entities/paper-diffusion-policy.md) | 已开源 · [依据](../../sources/papers/diffusion_policy_arxiv_2303_04137.md) |
| RDT-1B | [paper-rdt-1b](../entities/paper-rdt-1b.md) | 已开源 · [依据](../../sources/papers/rdt_1b_arxiv_2410_07864.md) |
| GraspVLA | [cn-os-graspvla](../entities/cn-os-graspvla.md) | 已开源 · [依据](../../sources/papers/graspvla_arxiv_2505_03233.md) |

### Planning

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| EmbodiedBrain | [paper-embodiedbrain](../entities/paper-embodiedbrain.md) | 已开源 · [依据](../../sources/papers/embodiedbrain_arxiv_2510_20578.md) |

### Tactile

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| Tactile-VLA | [paper-sa-2507-09160-tactile-vla-unlocking-vision-language-action-mod](../entities/paper-sa-2507-09160-tactile-vla-unlocking-vision-language-action-mod.md) | 已开源 · [依据](../../sources/papers/tactile_vla_arxiv_2507_09160.md) |

### 2026-VLA

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| ACE-Ego | [paper-sa-2606-17200-ace-ego-0-unifying-egocentric-human-and-robotic](../entities/paper-sa-2606-17200-ace-ego-0-unifying-egocentric-human-and-robotic.md) | 已开源 · [依据](../../sources/papers/ace-ego-0_arxiv_2606_17200.md) |
| LingBot-VLA | [lingbot-vla](../entities/lingbot-vla.md) | 已开源 · [依据](../../sources/papers/lingbot_vla_arxiv_2601_18692.md) |
| DM0.5 / Dexbotic（原条目为 DM0） | [dexmal-dm05](../entities/dexmal-dm05.md) | 已开源 · [依据](../../sources/blogs/dexmal_dm05.md) |
| OpenEAI-VLA | [paper-openeai-vla](../entities/paper-openeai-vla.md) | 待发布 · [依据](../../sources/papers/next500-20261212-rank-301.md) |

### 2026-WAM

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| Motus | [paper-sa-2512-13030-motus-a-unified-latent-action-world-model](../entities/paper-sa-2512-13030-motus-a-unified-latent-action-world-model.md) | 已开源 · [依据](../../sources/papers/motus_arxiv_2512_13030.md) |
| EnerVerse-AC | [paper-sa-2501-01895-enerverse-envisioning-embodied-future-space-for](../entities/paper-sa-2501-01895-enerverse-envisioning-embodied-future-space-for.md) | 已开源 · [依据](../../sources/papers/sun_awesome_wm_2501_01895_enerverse-envisioning-embodied-future-sp.md) |
| MemoryWAM | [paper-memorywam](../entities/paper-memorywam.md) | 已开源 · [依据](../../sources/papers/memorywam_arxiv_2606_20562.md) |

### 2026-Manipulation

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| Dexora | [paper-dexora](../entities/paper-dexora.md) | 已开源 · [依据](../../sources/papers/last500-inbound-health-20261212-223.md) |

### 2026-Loco

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| LeTools | [letools](../entities/letools.md) | 已开源 · [依据](../../sources/repos/letools-learning.md) |
| HumanTracker | [paper-humantracker](../entities/paper-humantracker.md) | 已开源 · [依据](../../sources/papers/humantracker_arxiv_2608_13555.md) |
| LIMMT / GQS | [limmt-gqs-motion-curation](../methods/limmt-gqs-motion-curation.md) | 已开源 · [依据](../../sources/papers/limmt_arxiv_2606_06953.md) |

### Awesome

| 项目 | 节点 | 早期标注与核对依据 |
|------|------|------|
| Awesome Legged Locomotion | [awesome-legged-locomotion-learning](../entities/awesome-legged-locomotion-learning.md) | 已开源 · [依据](../../sources/repos/awesome-legged-locomotion-learning.md) |
| Awesome Physical AI | [awesome-physical-ai-natnew](../entities/awesome-physical-ai-natnew.md) | 已开源 · [依据](../../sources/repos/awesome_physical_ai_natnew_readme_reading_pa7k2.md) |
| Embodied-AI-Daily | [cn-os-embodied-ai-daily](../entities/cn-os-embodied-ai-daily.md) | 已开源 · [依据](../../sources/repos/final331-20261212-91.md) |


## 工程实践与选型

| 场景 | 对照方式 | 入口 |
|---|---|---|
| 桌面操作 | 固定相机和动作空间，分别测语言目标变化、物体初始姿态变化 | [OpenVLA](../entities/paper-openvla.md)、[Diffusion Policy](../entities/paper-diffusion-policy.md) |
| 足式运动 | 分开报告风格匹配和环境变化后的恢复，不合并为一次成功率 | [AMP 实现](../entities/amp-for-hardware.md)、[RMA](../entities/paper-rma-rapid-motor-adaptation.md) |
| 长程操作 | 给每次重规划留时间戳，分开记录预测偏差、执行延迟与子任务失败 | [Fast-WAM](../entities/paper-fast-wam.md)、[EmbodiedBrain](../entities/paper-embodiedbrain.md) |

## 局限与边界

原刊仅有摘录。表中 36 项按已有实体和一手资料归档核对，未重建原稿。早期标注“已开源”可能仅指代码。复现实验仍需检查对应提交、权重、数据和任务脚本。目录项目只能证明入口可查。

## 关联页面

- [VLA](../methods/vla.md)
- [World Action Models](../concepts/world-action-models.md)
- [VLA 开源复现景观 2025](../overview/vla-open-source-repro-landscape-2025.md)
- [Locomotion](../tasks/locomotion.md)

## 参考来源

- [wechat_robot_engineer_embodied_frontier_algorithms_2026-09-23.md](../../sources/blogs/wechat_robot_engineer_embodied_frontier_algorithms_2026-09-23.md)

## 推荐继续阅读

- [VLA-Adapter](../entities/paper-vla-adapter.md)
- [Fast-WAM](../entities/paper-fast-wam.md)
- [EmbodiedBrain](../entities/paper-embodiedbrain.md)

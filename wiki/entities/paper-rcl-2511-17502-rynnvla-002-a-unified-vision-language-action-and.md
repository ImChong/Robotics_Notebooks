---
type: entity
tags:
- paper
- awesome-world-action-models-rcl
- rcl-wam-catalog
- repo
- china-embodied-opensource
- open-source
- project
status: complete
updated: 2026-10-06
arxiv: '2511.17502'
venue: arXiv preprint
summary: 'RynnVLA-002 finetunes a shared Chameleon backbone for action prediction and action-conditioned image prediction, then adds a parallel continuous-action head. Its strongest evidence is mutual training benefit: better exec'
related:
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/generative-world-models.md
- ../methods/vla.md
- ../tasks/manipulation.md
- ../tasks/locomotion.md
- ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
- ../entities/humanoid-motion-intelligence.md
- ../queries/china-domestic-opensource-424-coverage.md
sources:
- ../../sources/papers/rcl_awesome_wam_2511_17502_rynnvla-002-a-unified-vision-language-ac.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
- ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
- ../../sources/repos/rynnvla-002.md
original: ../../sources/papers/rcl_awesome_wam_2511_17502_rynnvla-002-a-unified-vision-language-ac.md
institutions:
- alibaba
project_id: rcl-2511-17502-rynnvla-002-a-unified-vision-language-action-and
---

# RynnVLA-002

**RynnVLA-002: A Unified Vision-Language-Action and World Model** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 470/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

RynnVLA-002 finetunes a shared Chameleon backbone for action prediction and action-conditioned image prediction, then adds a parallel continuous-action head. Its strongest evidence is mutual training benefit: better executed policies and better held-out visual predictions. Policy inference uses no imagined-image rol...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- RynnVLA-002 finetunes a shared Chameleon backbone for action prediction and action-conditioned image prediction, then adds a parallel continuous-action head. Its strongest evidence is mutual training benefit: better executed policies and better held-out visual predictions. Policy inference uses no imagined-image rol...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 470/564 |
| 分组 | WAMs |
| 出处 | arXiv preprint |
| 论文 | <https://arxiv.org/abs/2511.17502> |
| 子类 / 象限 | 联合视频动作建模 |

## 核心机制（归纳）

### 策展导读要点

RynnVLA-002 finetunes a shared Chameleon backbone for action prediction and action-conditioned image prediction, then adds a parallel continuous-action head. Its strongest evidence is mutual training benefit: better executed policies and better held-out visual predictions. Policy inference uses no imagined-image rol...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

### 方法流程图

```mermaid
flowchart TD
  OBS["视觉观测与语言指令输入"] --> BB["共享 Chameleon 主干微调"]
  BB -->|"联合训练目标 1"| IMG["动作条件图像预测 (世界模型分支)"]
  BB -->|"联合训练目标 2"| ACT_DIS["动作预测分支"]
  BB --> CONT["并行连续动作头 (Continuous-Action Head)"]
  CONT -->|"推理时无需想象图像 rollout"| EXEC["策略动作执行"]
```

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2511.17502) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单中的贡献描述可能未涵盖论文后续版本的修订细节，判断差异时应核对各自原文的问题设定与评测口径。

## 结论

**这一页能给你的是「RynnVLA-002」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 项目资源与工程补充

### 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 阿里巴巴 |
| 类别 | VLA/操作模型 |
| 官方组织 | https://github.com/amap-cvlab、https://github.com/alibaba-damo-academy |

## 工程实践

1. 从官方 GitHub 组织检索 `alibaba-damo-academy/RynnVLA-002 @ e548ccc` 并核对 Chameleon 权重与 `Pretokenize` / `NoPretokenize` 两条训练管线。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 源码运行时序图

以下对齐 `alibaba-damo-academy/RynnVLA-002 @ e548ccc`（`README.md` 与 `rynnvla-002/`）的 Pretokenize 联合训练与 LIBERO 仿真评估流程：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as 开发者 shell
    participant Prep as action_state_model_conv_generation.py / world_model_bi_views_conv_generation.py
    participant Tok as pretoken_state_action_model.py / pretoken_world_model.py
    participant Tr as libero_goal_his_2_*.sh (联合训练)
    participant Ev as evals_libero/eval_libero_goal_*_{continous,discrete}.sh

    CLI->>Prep: 预处理 LIBERO 与生成 VLA + World Model 对话样本
    Prep->>Tok: 用 Chameleon 分词器将图像/动作离散化并 concate_record_libero.sh 拼接
    Tok-->>Tr: 输入统一多模态 token 数据
    Tr->>Tr: 共享 Chameleon 骨干联合训练动作与视觉预测
    CLI->>Ev: 配置 checkpoint_path 启动连续或离散动作头 LIBERO 评估
    Ev-->>CLI: 返回各任务套件操作成功率与视觉生成评估
```

### 局限与风险

- 公众号清单为 **策展快照**（2026-09-06）；仓库更名、归档或许可证变化须回官方组织页核实。
- **开源状态**：以仓库 README 与 release 为准（入库日按文章描述归纳，未逐仓 clone 验证）。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [vla](../methods/vla.md)
- [locomotion](../tasks/locomotion.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2511_17502_rynnvla-002-a-unified-vision-language-ac.md`](../../sources/papers/rcl_awesome_wam_2511_17502_rynnvla-002-a-unified-vision-language-ac.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2511.17502>

- [RynnVLA-002 源码归档](../../sources/repos/rynnvla-002.md)（<https://github.com/alibaba-damo-academy/RynnVLA-002>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2511.17502)

- [阿里巴巴 官方组织](https://github.com/amap-cvlab)

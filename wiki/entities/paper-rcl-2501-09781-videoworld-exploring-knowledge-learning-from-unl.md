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
updated: 2027-01-02
arxiv: '2501.09781'
venue: '2025'
summary: VideoWorld predicts compact multi-step dynamics codes alongside video frames, then converts predictions into task operations. On rendered 9×9 Go and simulated robot tasks, this representation substantially improves over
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
- ../../sources/papers/rcl_awesome_wam_2501_09781_videoworld-exploring-knowledge-learning.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
- ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
- ../../sources/repos/videoworld.md
original: ../../sources/papers/rcl_awesome_wam_2501_09781_videoworld-exploring-knowledge-learning.md
institutions:
- bytedance
project_id: rcl-2501-09781-videoworld-exploring-knowledge-learning-from-unl
authors:
  - "Zhongwei Ren"
  - "Yunchao Wei"
  - "Xun Guo"
  - "Yao Zhao"
  - "Bingyi Kang"
  - "Jiashi Feng"
  - "Xiaojie Jin"
---

# VideoWorld

**VideoWorld: Exploring Knowledge Learning from Unlabeled Videos** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 528/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2501.09781v2 作者元数据](https://arxiv.org/abs/2501.09781v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

VideoWorld predicts compact multi-step dynamics codes alongside video frames, then converts predictions into task operations. On rendered 9×9 Go and simulated robot tasks, this representation substantially improves over video-only prediction. Expert-curated training data, language conditioning and a separately super...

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

- VideoWorld predicts compact multi-step dynamics codes alongside video frames, then converts predictions into task operations. On rendered 9×9 Go and simulated robot tasks, this representation substantially improves over video-only prediction. Expert-curated training data, language conditioning and a separately super...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 528/564 |
| 分组 | WAMs |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2501.09781> |
| 子类 / 象限 | 视觉规划与IDM · 潜空间预测与JEPA · Q4 · Dual-system × IDM |

## 核心机制（归纳）

### 策展导读要点

VideoWorld predicts compact multi-step dynamics codes alongside video frames, then converts predictions into task operations. On rendered 9×9 Go and simulated robot tasks, this representation substantially improves over video-only prediction. Expert-curated training data, language conditioning and a separately super...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

### 方法流程图

```mermaid
flowchart LR
  IN["无标注视频 / 语言条件与任务输入"] --> PRED["前向预测: 视频帧 + 紧凑多步动力学编码 (Dynamics Codes)"]
  PRED --> CONV["动作转换 / 逆动力学映射 (IDM)"]
  CONV --> OP["任务操作输出 (9x9 Go / 仿真机器人任务)"]
```

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2501.09781) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单中的贡献描述可能未涵盖论文后续版本的修订细节，判断差异时应核对各自原文的问题设定与评测口径。

## 结论

**这一页能给你的是「VideoWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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
| 机构 | 字节跳动机器人团队 |
| 类别 | 世界模型 |
| 官方组织 | https://github.com/ByteDance-Seed、https://github.com/bytedance |

## 工程实践

1. 从官方 GitHub/Gitee 组织检索 `VideoWorld` 仓库（`ByteDance-Seed/VideoWorld @ 3dc3e56`）并核对 README 许可与依赖（含 CALVIN 与 KataGo 测试环境）。
2. 对照本库 [424 项覆盖索引](../queries/china-domestic-opensource-424-coverage.md) 查看同公司其它入口是否共用训练/部署链路。
3. 若与既有方法页（如 RL 框架、VLA、SDK）主题相同，优先读关联页中的「开源入口」小节，避免重复维护平行叙事。

## 源码运行时序图

以下对齐 `ByteDance-Seed/VideoWorld @ 3dc3e56`（`VideoWorld/README.md`）中 CALVIN 机器人控制任务的二阶段训练与仿真测试入口：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as 开发者 shell
    participant LDM as ./LDM/tools/calvin_ldm_train.sh
    participant TR as ./tools/calvin_train.sh
    participant EV as ./tools/calvin_test.sh
    participant CAL as CALVIN 仿真与策略模块

    CLI->>LDM: 阶段 1：训练 Latent Dynamics Model (基于 Magvit 权重压缩视觉动态)
    LDM-->>CLI: 保存 calvin_fsq.pth 隐动态码本与编码器权重
    CLI->>TR: 阶段 2：启动自回归 Transformer 世界模型训练
    TR-->>CLI: 保存 calvin_model.pth
    CLI->>EV: 替换评估脚本 multistep_sequences.py 并启动测试
    EV->>CAL: 多步规划 rollout 并输出 CALVIN 操作任务成功率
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

- [`sources/papers/rcl_awesome_wam_2501_09781_videoworld-exploring-knowledge-learning.md`](../../sources/papers/rcl_awesome_wam_2501_09781_videoworld-exploring-knowledge-learning.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2501.09781>

- [VideoWorld 源码归档](../../sources/repos/videoworld.md)（<https://github.com/ByteDance-Seed/VideoWorld>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2501.09781)

- [字节跳动机器人团队 官方组织](https://github.com/ByteDance-Seed)

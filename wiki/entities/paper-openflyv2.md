---
type: entity
project_id: openflyv2
tags:
  - paper
  - planning
  - perception
status: draft
updated: 2026-12-15
arxiv: "2610.39287"
code: https://github.com/SHAILAB-IPEC/OpenFlyV2
related:
  - ../queries/robot-perception-stack-selection-loop.md
  - ../tasks/locomotion.md
  - ../tasks/vision-language-navigation.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-10-30-28-papers-technology-map.md
sources:
  - ../../sources/papers/openflyv2_arxiv_2610_39287.md
  - ../../sources/repos/openflyv2.md
  - ../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md
summary: "OpenFlyV2（arXiv:2610.39287）：OpenFlyV2 共享视觉语言表征，用运动记忆与动作先验降低机载推理负担。"
original:
  - ../../sources/papers/openflyv2_arxiv_2610_39287.md
  - ../../sources/repos/openflyv2.md
---

# OpenFlyV2（arXiv:2610.39287）

**OpenFlyV2**（*OpenFlyV2: An onboard vision-language-action model for aerial perception and navigation*，[arXiv:2610.39287](https://arxiv.org/abs/2610.39287)，[代码](https://github.com/SHAILAB-IPEC/OpenFlyV2)）来自 [具身智能小站 2026-10-30 盘点](../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md)，属「规划、感知与建图」组。

## 一句话定义

**OpenFlyV2 共享视觉语言表征，用运动记忆与动作先验降低机载推理负担。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| OpenFlyV2 | OpenFlyV2: An onboard vision-language-action model for aerial perception and navigation | 本文方法 / 基准的简称 |

## 为什么重要

- 让语言导航模型真正运行在无人机上。论文报告仿真到真机导航，四地汇总结果包含训练重建场景和未见地点，须区分两者。
- 开源结论：**已开源**（步骤 2.5，2026-10-30）。仓库可达（git ls-remote）。
- 同期同组工作见 [进度奖励、接触监督与规划验证：具身智能小站 10-30 期 28 篇阅读坐标](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)。

## 核心机制

视觉语言骨干把当前帧、指令和压缩历史编码成共享特征。MAM（Motion-Adaptive Memory）保留与飞行动作关联的视觉事件，MSP（Motion-Structured Prior）为动作专家提供结构化初始轨迹。短时轨迹由独立跟踪器转成速度和偏航指令。

```mermaid
flowchart LR
    Frame["当前图像与语言指令"] --> VLM["共享视觉语言骨干"]
    Memory["MAM 压缩的历史"] --> VLM
    VLM --> Expert["动作专家"]
    Prior["MSP 轨迹先验"] --> Expert
    Expert --> Wpts["短时航点"]
    Wpts --> Tracker["机载航点跟踪"]
```

## 源码运行时序图

对应官方公开仓库的本地仿真评测分支，入口为 python -m evaluation。

```mermaid
sequenceDiagram
    participant E as evaluation/__main__.py
    participant S as SimEnv
    participant P as AeroBrainPolicy
    E->>S: start_episode(sample)
    E->>P: reset(policy_sample)
    loop 到达终止条件或步数上限
        E->>S: observe()
        S-->>E: 当前观测
        E->>P: act(observation)
        P-->>E: delta_xyz 与 stop
        E->>S: advance(delta_xyz, stop)
    end
    E->>S: finalize_episode(sample_idx)
    S-->>E: 成功、SPL 和 OSR 等指标
```

## 实验与评测

- arXiv v3 报告仿真成功率为已见场景 63.25%（506/800）、未见场景 51.33%（154/300）。成功要求终点距目标不足 25 m，且全程未检测到碰撞。
- 真机十地共 300 次，人工按指令遵循和最终图像判定成功，汇总 53.33%（160/300），其中未见场景为 127/233。仿真和真机判据分别统计。
- Jetson Orin NX 上报告 10 Hz 产生一组 12 航点。消融中 MAM 使单次动作专家推理由 80 ms 降至 20 ms；这一时间对应子模块。

## 与其他工作对比

- 横向索引见 [进度奖励、接触监督与规划验证：具身智能小站 10-30 期 28 篇阅读坐标](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

OpenFlyV2 在同一机载模型内完成语言理解和短时航点生成。v3 的跨场地飞行结果扩大了评测范围，真机完成率仍受地标辨识影响。

1. 成功率按已见、未见场景分别汇报。
2. 将动作头耗时、完整观测到命令延迟和更新频率分别量测。
3. 复现时保留论文版本、固定数据清单和构建时的场景参数。

## 工程实践

用官方固定的 1,100 回合清单逐个环境评测，给每个检查点和环境单独保存 JSONL。场景资产和点云从上游导航文档列出的途径准备。比较 MSP 时记录先验校准使用的环境行和数据。

## 局限与风险

实机失败多发生在地标误辨和转向累积偏差。v3 附录 S1–S7 及逐试验数据尚未核完，表外的逐地点数字和完整延迟分解保留为待核查。

## 关联页面

- [locomotion](../tasks/locomotion.md)
- [vision-language-navigation](../tasks/vision-language-navigation.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-10-30-28-papers-technology-map](../overview/embodied-station-2026-10-30-28-papers-technology-map.md)
- [Query：机器人视觉感知栈选型](../queries/robot-perception-stack-selection-loop.md)

## 参考来源

- [OpenFlyV2 官方仓库](../../sources/repos/openflyv2.md)

- [openflyv2_arxiv_2610_39287.md](../../sources/papers/openflyv2_arxiv_2610_39287.md)
- [wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md](../../sources/blogs/wechat_embodied_station_28_papers_event2reward_progress_rewards_2026-10-30.md)
- [arXiv:2610.39287](https://arxiv.org/abs/2610.39287)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.39287)
- [https://github.com/SHAILAB-IPEC/OpenFlyV2](https://github.com/SHAILAB-IPEC/OpenFlyV2)

---
type: entity
project_id: egotrack
arxiv: "2612.25410"
code: https://github.com/blinleaf/EgoTrack
tags: [paper, egocentric, human-video, loco-manipulation, wam, unitree-g1, zju, shanghai-ai-lab, sjtu, fudan, tsinghua, ustc]
status: complete
updated: 2026-12-28
summary: "以 BFM 原生五点骨盆系增量统一公开视频（308K 段）、仿真 ILC 校正人类任务示范与遥操作，预训练 6B 双专家 WAM 在 G1 真机仅 5 条遥操作即达 63.2% 进程成功。"
original: ../../sources/papers/egotrack-arxiv-2612-25410.md
sources:
  - ../../sources/papers/egotrack-arxiv-2612-25410.md
  - ../../sources/repos/egotrack.md
  - ../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md
related:
  - ../tasks/loco-manipulation.md
  - ../concepts/world-action-models.md
  - ../methods/whole-body-motion-tracking.md
  - ../concepts/motion-retargeting.md
  - ../overview/embodied-ai-year-end-39-projects-technology-map.md
---

# EgoTrack：从人类第一视角示范学习人形移动操作

[arXiv:2612.25410v1](https://arxiv.org/abs/2612.25410v1) · [仓库（Code coming soon）](https://github.com/blinleaf/EgoTrack)

## 一句话定义

通过共享的 BFM 原生五点骨盆系增量动作空间串联公开第一视角视频预训练（308K 段）与「仿真回放 + ILC 补偿 + 头部相机视角重建」任务微调管线，仅用 5 条遥操作即可在 Unitree G1 上实现全身移动操作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| BFM | Behavior Foundation Model | 本文底层 50 Hz 全身跟踪控制器（ScaleBFM） |
| ILC | Iterative Learning Control | 仿真回放中修正腕与骨盆指令的迭代学习控制 |
| WAM | World-Action Model | 联合预测未来第一视角视频与运动指令的 6B 模型 |
| SQP | Sequential Quadratic Programming | 满足自碰撞与运动学约束的双臂重定向求解 |
| MoT | Mixture-of-Transformers | 5B 视频专家与 1B 动作专家共享注意力的架构 |

## 核心信息

| 项目 | 说明 |
|------|------|
| 论文标题 | EgoTrack: Learning Humanoid Loco-Manipulation from Human Egocentric Demonstrations |
| 机构 | 浙江大学（ZJU）、上海人工智能实验室（Shanghai AI Lab）、上海交通大学（SJTU）、复旦大学（Fudan）、清华大学（Tsinghua）、中国科学技术大学（USTC） |
| 版本 | arXiv:2612.25410v1（2026-12-15） |
| 平台 / 数据 | 29-DoF Unitree G1 + Revo1/Dex3；`EgoTrack-Public` 308K 段（1,083 h）；`EgoTrack-Capture` 274 段（2.0 h） |
| 开源状态 | 宣称将开源（GitHub 仓仅含 `README.md` 与示意图，标注 `Code coming soon`） |

## 为什么重要

直接将人手第一视角视频配上重定向关节指令训练人形策略存在两大错位：一是人弯腰与机器人平衡响应不同，造成腕部和骨盆跟踪误差；二是机器人头部相机跟随身体一起运动，原视频视角与实际部署视角明显偏移（实测中位偏差达 10.1–18.3 cm / 8.0°–18.6°）。

## 核心原理

1. **BFM 原生五点动作空间**：在当前骨盆系下编码骨盆、双掌、双踝五点增量 $(\Delta \mathbf{p}, \Delta \bm{\phi})$（预训练 30D，微调加双手夹爪共 32D），预测 40 步（50 Hz 下 0.8 s），部署时由 `EgoInfra` 积分成世界系目标送冻结+门控适配器微调的 ScaleBFM，无需逆动力学模型。
2. **双阶段数据对齐管线**：
   - `EgoTrack-Public`（EgoDex + Nymeria，308K 段）：保留原始视角、把虚拟机器人对齐到相机位姿，SAM 3.1/2.1+CoTracker3 抹人臂并按 SQP 渲染 G1 双臂（Dex3/Revo1），E2FGVI 补背景，Depth Anything 3 处理手物遮挡。
   - `EgoTrack-Capture`（PICO+5 追踪器+胸前复刻头摄，3 任务共 274 段，导出率 89.5%，过 95 分位 5 cm 误差门控）：在 MuJoCo 经部署 BFM 回放并做 3 轮 ILC 修正，按实际到达的头摄位姿重投影视频（Warp + E2FGVI + DiffuEraser 渲染完整 G1）。
3. **6B 双专家 WAM**：Wan2.2-TI2V-5B 视频专家 + 1B 动作专家共享注意力；推理先单步视频去噪缓存再生成动作；附带像素掩码重建损失 $\mathcal{L}_{\mathrm{spatial}}$（$\lambda_{\mathrm{sp}}=0.1$）强化手物局部表征。
4. **EgoInfra 与执行层**：统一 HDF5 格式与单调时钟；新 chunk 从上一段预测姿态而非实测姿态起步，并向训练期躯干倾角和地面接触拉回以防漂移。

## 流程总览

```mermaid
flowchart TD
  PUB["EgoDex / Nymeria 公开视频"] --> P1["相机锚定 + 抹人臂渲染 G1 臂（308K 段）"]
  CAP["PICO 无机器人任务采集"] --> P2["MuJoCo BFM 回放 + 3 轮 ILC 补偿"]
  P2 --> P3["按执行头摄位姿重建视角（274 段）"]
  P1 --> WAM["Stage 1 预训练：6B 双专家 WAM + 掩码重建"]
  P3 --> FT["Stage 2 微调：人类对齐数据 + 5 条遥操作"]
  WAM --> FT
  FT --> DEP["EgoInfra 积分 50 Hz 目标 → ScaleBFM → G1 真机"]
```

## 源码运行时序图

**不适用**（截至 2026-12-28 官方仓库 `blinleaf/EgoTrack` 仅含 `README.md` 与 `assets/`，标注 `Code coming soon`）。

## 实验与评测

- **三主任务真机评测（Unitree G1，各 12 次，共 36 次）**：
  - 仅 5 条遥操作：平均进程成功 32.9%，整项完成 **3/36（8.3%）**。
  - 仅 80 条遥操作：平均进程成功 44.1%，整项完成 7/36（19.4%）。
  - **EgoTrack（5 条遥操作）**：平均进程成功 **63.2%**，整项完成 **14/36（38.9%）**；仅 2 条遥操作亦达 53.5%（10/36）。
- **预训练消融**：固定微调数据去掉 `EgoTrack-Public` 预训练，平均进程成功从 63.2% 跌至 46.7%（**-16.5 pp**），整项完成从 38.9% 跌至 13.9%（**-25.0 pp**）。
- **ILC 追踪误差（283 段）**：直接指令腕部平均位置误差 8.56 cm → 第 2 轮 3.39 cm → 按段选最优 **3.09 cm**（降 63.9%），姿态由 26.8° 降至 15.8°。
- **双臂搬箱（独立预算）**：40 人类 + 5 遥操作达 **12/15**，5 或 35 条纯遥操作均 **0/15**。

## 与其他工作对比

- 相比 **EgoAlign**（保留人视角）：EgoTrack 在任务微调阶段沿部署控制器实际到达的头部相机位姿重建视角，同时消除动作与视角错位。
- 相比 **Phantom / Masquerade**：EgoTrack 不止替换手臂，还以骨盆系五点 BFM 增量统一全身移动操作。
- 与 [MetHoR](paper-methor.md) 互补：上游人手追踪质量直接影响 ILC 重定向初值。

## 工程实践

- 机器数据占比不是越高越好：80 条遥操作混入 50% 机器人帧（48.4%）反而低于 25%（55.1%）与 5 条自然混合（63.2%）。
- 导出门控设定为 95 分位腕误差 ≤5 cm，实际上传 306 段产出 274 段（89.5%）。

## 局限与风险

- 单一机器人平台、分任务独立训练策略，尚未验证跨未见任务泛化与外部方法真机横评。
- T3 叠衣/入洗衣机（长程可变形）整项完成率仍仅 8.3%（虽进程成功 46.4%）。
- 公开预训练数据为纯运动学标签；ILC 各步骤对真机最终收益的独立消融尚未完成；部署依赖外部 VIVE 定位器获取水平位置。

## 结论

**一句话总判：人形移动操作吃人类第一视角数据的核心不是「凑更多轨迹」，而是把指令、本体状态与头摄视角对齐到同一个实际执行过的机器人轨迹上。**

1. **预训练与微调分层对齐**：预训练保留原视角扩规模（308K），微调必须走控制器回放 + 视角重建消偏差。
2. **用进程成功 + 整项完成双报**：长程任务（如 T3）进程成功大幅提升但整项完成仍低，避免单一指标误导。
3. **警惕过量遥操作冲淡多样性**：少量遥操作（5 条）补齐机器人端分布即可，盲目提高采样占比反降性能。
4. **控制 ILC 迭代过拟合**：固定第 3 轮位置误差微反弹，按段选取最优迭代明显更稳。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [世界–动作模型](../concepts/world-action-models.md)
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)
- [动作重定向](../concepts/motion-retargeting.md)
- [具身智能年末 39 项目技术地图](../overview/embodied-ai-year-end-39-projects-technology-map.md)

## 参考来源

- [EgoTrack 论文全文归档（arXiv:2612.25410）](../../sources/papers/egotrack-arxiv-2612-25410.md)
- [EgoTrack GitHub 仓核查](../../sources/repos/egotrack.md)
- [具身智能研究室年末 39 项目盘点](../../sources/blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 推荐继续阅读

- [EgoTrack arXiv 原文](https://arxiv.org/abs/2612.25410)
- [EgoTrack GitHub 仓库](https://github.com/blinleaf/EgoTrack)

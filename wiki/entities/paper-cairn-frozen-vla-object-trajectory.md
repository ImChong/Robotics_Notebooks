---
type: entity
project_id: cairn-frozen-vla-object-trajectory
arxiv: "2611.34914"
tags: [paper, vla, manipulation, flow-matching, motion-planning, upenn, athena-rc]
status: complete
updated: 2026-11-29
summary: "Cairn 从抓取后的场景和物体点云生成 SE(3) 搬运路线，在测试时与冻结 π0.5 双向协商；1,941 个留出布局上由 24.5% 升至 95.1%，但从已抓起物体开始。"
original:
  - ../../sources/papers/cairn_arxiv_2611_34914.md
sources:
  - ../../sources/papers/cairn_arxiv_2611_34914.md
related:
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../concepts/flow-matching-embodied-policy.md
  - ./paper-omniguide-spatial-guidance-fields.md
  - ./paper-pi05-open-world-vla.md
---

# Cairn：以物体为中心的三维轨迹引导冻结 VLA / Object-Centric 3D Trajectory Priors for Steering Frozen VLAs

## 一句话定义

冻结的 VLA 负责怎么抓、怎么动；Cairn 用学到的三维路线告诉它手里物体该往哪里走、该在哪里转，并反过来用策略的动作意图选择路线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 冻结的 π0.5 仍生成机器人动作 |
| DoF | Degrees of Freedom | 物体路点包含三维位置和三维旋转，共六自由度 |
| CLIP | Contrastive Language-Image Pre-training | 先验用其特征编码语言指令 |
| RRT | Rapidly-exploring Random Tree | 已给定目标下的采样式规划对照 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Agelos Kratimenos、Kostas Daniilidis、Evangelos Chatzipantazis |
| 机构 | 宾夕法尼亚大学（University of Pennsylvania）、雅典娜研究中心（Athena RC） |
| 原文 | [arXiv:2611.34914v1](https://arxiv.org/html/2611.34914v1)，2026-11-25 预印本 |

## 为什么重要

同一个末端几何路径可以把长盒从门缝送过去，也可能让盒子横着卡住。用持物位姿而不是夹爪位置来规划才看得到这个差异；路线也不规定每个路点的到达时间，低层策略可以自行调整步调。

## 核心原理

1. **训练独立的路线先验。** 从场景与持物 RGB 点云、抓取位姿及语言采样到释放为止的 SE(3) 路线；点云特征缓存，局部注意力每次按当前路点重新选邻居。位置与旋转共同决定弧长，用 rectified flow 训练，无须以机器人动作为先验标签。真实可执行的训练路线来自重锚定示范、绕障碰撞检查与仿真验收。
2. **低层意图上行。** 抓取时确定末端到物体的刚性变换，先让冻结 π0.5 无引导采样但不执行；把动作预测变成持物轨迹，按平移弧长匹配并拉动先验候选。拒绝几何不清的路线，在其余路线中选中心候选；随后低频重权重或重采样。
3. **高层路点下行。** 另做一次引导去噪，对准下一路点而不锁定到某控制时刻。位置残差通过动作解码、运动学及刚性抓取转换，使用 3×3 阻尼 Gauss–Newton 解，另加旋转和夹持/释放项，不反传穿过 VLA 网络；执行动作块的短前缀后再观测。

```mermaid
flowchart LR
  D["重锚定示范、障碍与替代路线"] --> T["仿真验收并训练物体路线先验"]
  O["抓取后：点云、刚性抓取变换、指令"] --> P["采样多条 SE(3) 路线"]
  T --> P
  I["冻结 VLA 的无引导动作意图，不执行"] --> R["整形、筛除不清路线并选路"]
  P --> R
  R --> G["下一稀疏路点引导冻结 VLA 去噪"]
  G --> E["执行短前缀并重新观测"]
  E --> I
```

## 实验与评测

| 测试口径 | 原文结果 | 读法 |
|---|---|---|
| LIBERO-Shift | 24.5%→95.1%；转向场景 13.4%→88.8% | 1,941 个留出布局、每布局三个种子；从夹住物体开始，机器人或物体触障即失败 |
| 标准 LIBERO | 冻结 π0.5 加引导 96.5%→97.0%；在生成布局与 LIBERO 示范上联合微调的比较策略为 70.5% | 针对论文设置，不是对所有微调法的结论 |
| 第三方 LIBERO-PRO 位置扰动 | 全体 27.3%→38.0%；可引导子集 54.4%→81.1% | 40 任务 × 50 次，从抓取前开始；仅正确抓取且单次搬运才引导 |
| Franka FR3，冻结 π0.5-DROID | 无障碍碗 10/10→10/10；绕箱入碗 0/10→9/10；放柜顶 0/10→8/10 | 实验室扫描构建仿真数据微调路线先验，无真实示范；三个固定小样本任务 |

## 与其他工作对比

- [OmniGuide](paper-omniguide-spatial-guidance-fields.md) 同样给冻结策略做几何引导，但此论文的 OmniGuide 对照使用末端局部避障场及目标吸引项；Cairn 给的是持物整段路线和朝向，即使先知道目标位置，局部吸引也可能卡在挡板前。
- 引用的 3D HAMSTER 对照给末端的位置路线，不包含物体旋转；论文将两者接在同一 Cairn 引导低层上比较。这个差异与门缝转向的任务要求有关，不能外推到所有末端规划。
- 定死抓取时的路线后，在 LIBERO-PRO 被引导子集下降 2.3 个百分点；在 LIBERO-Shift 的单种子消融变化很小。双向耦合的收益不是所有模式都相同。

## 工程实践

- 对比时同时记录路线选中率、抓取错/漏、耗尽时间及机械臂/持物触障，第三方数据要同时报全体和被引导子集。
- 论文在 B200 上测每动作块 128→190 ms，先验另有每抓取约 0.37 秒的采样；两种时钟不可混为端到端任务时间。部署还要测路线更新的尾延迟。
- **源码运行时序图：不适用。** 截至 2026-11-29 作者声明将开放，未核实可运行的 Cairn 实现、权重或数据。流程图为论文算法，不是经过执行核验的程序接口。

## 局限与风险

- 要求刚性持物、抓取后的可靠场景/物体点云和已知抓取变换。不能纠正拿错物体、需要多件物体或连续开抽屉等当前范围之外的操作。
- 基于点云的物体路线筛选不是整条机械臂闭环的安全证书。文中有持物跟上路线但机械臂触障的失败；真实环境应独立验证运动学可达性、清距和停机边界。
- 真机三项任务不支持全场景泛化判断。公开 v1 提及但未附补充材料，精确复现参数和部署配置仍欠核验。

## 结论

Cairn 验证了可以用训练过的物体路线先验改善冻结 VLA 的抓取后搬运，不需要为每套新布局更新低层权重。

- 需转向避障时优先规划持物 SE(3)，只有位置的路点不足以表示通过条件。
- 分开验收抓取、搬运、释放三段，再决定故障应由原策略、先验还是安全层处理。
- 使用稀疏空间路点，让低层保留节奏；不能把路线可行等同于整机运动无碰撞。

## 关联页面

- [VLA 方法](../methods/vla.md)与[流匹配策略](../concepts/flow-matching-embodied-policy.md)：区分模型权重和采样时引导。
- [操作任务](../tasks/manipulation.md)：将抓取前后拆开评估。
- [VLA 纵深路线](../../roadmap/depth-vla.md)：Stage 4 的冻结策略部署。
- [π0.5](paper-pi05-open-world-vla.md)：论文使用的底层策略。

## 参考来源

- [Cairn 原文归档](../../sources/papers/cairn_arxiv_2611_34914.md)

## 推荐继续阅读

- [OmniGuide 作者论文](https://arxiv.org/abs/2603.10052)

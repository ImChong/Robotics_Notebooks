---
type: entity
project_id: conditional-feasible-motion-families
tags: [paper, humanoid, perceptive-locomotion, amp, foot-placement, sim2real, unitree-g1, sdu]
status: complete
updated: 2027-01-02
arxiv: "2612.50214"
authors: [Xiaoyu Xu]
institutions: [sdu]
summary: "以入射状态、地形和命令为条件选择可行闭环运动族，冻结 AMP 专家后匹配轨迹监督残差；G1 固定交接在线摆幅选择 6/6，二维落足候选覆盖增加但尚未在线联合部署。"
sources:
  - ../../sources/papers/conditional-feasible-motion-families-arxiv-2612-50214.md
original:
  - ../../sources/papers/conditional-feasible-motion-families-arxiv-2612-50214.md
related:
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../methods/amp-reward.md
  - ./paper-terrain-traversal-without-motion-priors.md
  - ./paper-hiking-in-the-wild.md
---

# Beyond Task Routing：条件可行运动族

## 一句话定义

不是仅按地形分类选择专家，而是在已有反馈控制器上选择能跨越后续多个支撑面的闭环摆腿运动，控制落地后的稳定性。

## 英文缩写速查

| 缩写 | 全称 | 意义 |
|---|---|---|
| AMP | Adversarial Motion Priors | 对抗式动作先验 |
| SR | Success Rate | 完整路线成功率 |
| FRR | Feasibility Recovery Rate | 原候选都失败时新增候选恢复比例 |
| PFR | Post-exit Failure Rate | 到达出口后失败比例 |

## 为什么重要

同一台阶、同一命令，入射速度或俯仰角速度会改变可行运动集合。清过台阶不代表可以稳定完成后续支撑。候选库与选择器错误必须分开度量，否则新增运动自由度的收益可能被选择错误抵消。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 山东大学控制科学与工程学院、教育部机器智能与系统控制重点实验室 |
| 作者 | Xiaoyu Xu |
| 原文 | [arXiv:2612.50214v1](https://arxiv.org/abs/2612.50214v1)（2026-12-31） |
| 平台 | Unitree G1 29 关节、Isaac Lab / Isaac Sim 4.5.0、4×RTX 4090 |
| 开源状态 | 论文与附录公开；截至核对日未找到对应官方训练、部署代码、权重或项目网站 |

## 核心原理

1. 条件 χ=(x,G,c) 含控制器与本体入射状态、地形及命令。固定策略、时序与扰动，候选坐标 z 的成功闭环轨迹组成可行族。地形分类器只有在同类地形各被覆盖状态的成功候选交集非空时才可能全部成功。覆盖数减选择错误数才是完成数。
2. 冻结 Native AMP 与 Specialist AMP。动作等于 base + 摆幅×残差 + 侧移量×残差；匹配起点保留成功且足序相同的动作序列，通过 SVD 和坐标专属最小二乘拟合残差解码器；不是单纯平均参考动作。
3. 在摆腿脉冲前以两窗口深度/本体历史做 ExtraTrees 加权成对监督，选择小/大摆幅。另有仿真专家选择器，对地形、入射状态、出口与出口后生存概率建模，并以同起点配对标签训练。真机专家交接固定，不是在线切换专家。
4. 二维响应在固定接触顺序与正路线裕度下测有限差分 Jacobian。丰富坐标可能增加覆盖，但需要独立验证选择器、约束和后续稳定性；有限采样不能证明全局可行流形。

## 流程总览

```mermaid
flowchart TB
  A["冻结 Native 与 Specialist AMP"] --> B["匹配起点执行不同幅度与侧向候选"]
  B --> C["成功、足序和完整路线结果"]
  C --> D["坐标专属残差解码"]
  C --> E["成对结果训练摆幅选择器"]
  F["真机深度和本体历史"] --> E
  E --> G["选择两档幅度"]
  D --> G
  G --> H["固定专家交接与反馈控制"]
  H --> I["G1 持续支撑与路线出口"]
```

图据论文 Fig. 2、§IV、§V-G；二维联合选择仅候选实验，未在真机在线部署。公开源码未见，因此不绘制虚构的源代码调用图。

## 评测

| 实验 | 结果 | 边界 |
|---|---|---|
| 坐标专属 vs 平均 | 全步态检索 97.50 vs 50.31%；SR 92.50 vs 86.88% | 320 仿真查询 |
| 摆幅选择 | 1752/1800=97.33%；127/145 唯一可行状态选对 | 成对查表；闭环独立为 303/320 |
| 二维候选覆盖 | 897/900 vs 894/900；FRR 23/26 vs 20/26 | 同为八候选的 oracle 覆盖上限，不是控制成功率 |
| 专家选择 | SR 85.78% vs 特权几何路由 82.60% | 1920 成对状态，非真机路由 |
| G1 受控路线 | 小幅 4/6，大幅 5/6，选择器 6/6 | 两速度，每控制器每速度 3 次，固定交接 |
| 独立侧向测试 | σ₂ 中位数 18.72 mm，σ₂/σ₁=0.617，夹角 77.83° | 20 起点×9 坐标×3 次，局部线性响应非路线成功 |

## 对比

- [Terrain Traversal Without Motion Priors](paper-terrain-traversal-without-motion-priors.md) 侧重专家路由；本论文指出即便知道准确地形，按类别选固定专家仍可能受入射状态限制。
- [Hiking in the Wild](paper-hiking-in-the-wild.md) 扩展视觉跑酷任务，本工作重点是匹配初态产生候选结果并区分覆盖不足、选择失败。
- 对比不等于同一硬件或相同任务独立复现。

## 工程实践

在不同入射速度下对每一候选记录完整路线成功、出口后的失败及选择器错误；按相同初态、地形和时序做成对比较。仿真 200 Hz 物理步、50 Hz 控制步；真机 30 Hz 摄像头与控制异步，保留最近帧。不要把后验查表当作闭环控制验证。

## 局限

二维候选只在仿真覆盖实验以及真机独立的局部响应中验证，实际 G1 在线仅选择摆幅。公开源码、权重未见，无法独立复现。

## 结论

G1 控制 50 Hz、深度相机约 29.9 fps。仿真路线须确认出口且 12 s 无终止、保持边界。原 26 个双幅度失败状态中二维候选恢复 23 个，较同预算纯幅度多 3 个；二维选择器若多错 3 个，就抵消新增覆盖。泰山户外录像与受控 18 次试验不同，不据录像推断大规模成功率。当前真机是两档摆幅在线选择+固定专家交接；侧向调整仅单独受控验证。作者数据未独立复现，公开训练实现、权重缺失。

## 关联页面

- [台阶障碍感知式行走](../tasks/stair-obstacle-perceptive-locomotion.md)
- [AMP 奖励](../methods/amp-reward.md)
- [专家路由](paper-terrain-traversal-without-motion-priors.md)
- [Hiking in the Wild](paper-hiking-in-the-wild.md)

## 推荐继续阅读

- [AMP 奖励与动作先验](../methods/amp-reward.md)
- [原文附录 S.V–S.VII](https://arxiv.org/pdf/2612.50214v1) — 试验分母、候选覆盖与二维响应。

## 参考来源

- [完整原文及附录归档](../../sources/papers/conditional-feasible-motion-families-arxiv-2612-50214.md)

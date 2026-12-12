---
type: entity
tags: [paper, dexterous-manipulation, grasping, planning, control]
status: complete
updated: 2026-12-12
project_id: dexreach
project: https://clintonenwerem.com/dexreach/
arxiv: "2612.17331"
original: ../../sources/papers/dexreach-arxiv-2612-17331.md
related:
  - ../methods/grasp-pose-estimation.md
  - ../methods/trajectory-optimization.md
  - ../tasks/bimanual-manipulation.md
  - ./graspkit.md
sources:
  - ../../sources/papers/dexreach-arxiv-2612-17331.md
summary: "DexReach 在机械臂实际抓取姿态下重新求手指接触和可承受力，再联动转运规划与在线约束过滤。"
---

# DexReach: GPU-Accelerated, Task-Driven Whole-Body Grasp and Contact-Aware Motion Generation with Online Safety Filtering（任务驱动的全身抓取、接触感知规划与在线约束过滤）

## 一句话定义

DexReach 在机械臂实际抓取姿态下重新求手指接触和可承受力，再联动转运规划与在线约束过滤。

## 英文缩写速查
| 缩写 | 英文 | 此处含义 |
|---|---|---|
| IK | Inverse Kinematics | 将目标腕位姿转成机械臂姿态 |
| SDF | Signed Distance Field | 碰撞与闭合阶段的几何约束 |
| LP | Linear Program | 在摩擦和执行器力矩限制下检查任务力旋量 |
| CBF | Control Barrier Function | 在线约束过滤 |
| RTT | Round-Trip Time | 控制回路往返时间，区别于求解时间 |

## 为什么重要

浮动手在离线抓取姿态下可承受的载荷，不一定在手臂 IK 解下仍可维持。接触雅可比、重力和电机余量都会随构型改变；抓起并不代表能无碰地搬运、放下、释放和退出。

## 核心原理

- GPU 并行生成候选，按 SDF 闭合手指、求机械臂 IK，在实际到达构型重新闭合并验算指定任务力旋量集合。用批处理 LP 检查多面体摩擦近似与执行器约束，验证的是模型中定义的载荷。
- 对搬运候选先检查容器／碰撞和轨迹可达，再比较扰动仿真的保留率与力余量。路径选择与接触力优化共用几何计算，但链路不是只优化静态手掌姿态。
- 在线阶段使用姿态倾角、障碍和任务力约束修正名义命令；物体被移出抓取口袋时，触觉／RGB-D 门控抑制空提。下图为论文流程，不是源码运行时序。

```mermaid
flowchart LR
    A["深度／物体几何与任务约束"] --> B["候选闭合及手臂 IK"]
    B --> C["到达姿态重新闭合并验算载荷"]
    C --> D["放置可达、扰动仿真与接触轨迹"]
    D --> E["真机抓取门控与在线过滤"]
```

## 工程实践

区分冷启动规划、深度重建、名义轨迹生成、在线一次求解、完整 RTT 与任务用时。如果复核论文数字，固定目标物体、接触模型、容差和硬件。作者页代码按钮仍是 Coming Soon，不把 GraspKit 或 cuRobo 的已开源实现当成 DexReach，故不绘制源码运行时序。

## 实验与评测

- 仿真的不同协议不能混用：与 CAMP 比较约束运动查询 **99.2% 对 87.5%**；Newton 的 HOPE 抓取提升试验与 GraspGen-X 为 **88% 对 56%**；并发双臂扰动试验 **53/81 对 40/81**。177 物体的大样本比较不是 177 个真机物体试验。
- **真机 §VI-H**：26 DoF Dual RealHand A7–L6；移动障碍下完成开口容器搬运。RTX 5070 Ti 求解／往返中位数 **4.3／24.3 ms**，8 GB Orin NX 为 **36.0／54.2 ms**。同章桌面感知重建的 Orin **1.51–1.52 s** 与缓存后十抓取规划 **178.0–178.6 s** 是同表不同阶段，不是在线频率。

## 与其他工作对比

BODex 和 FRoGGeR 对照定位了浮动手或静态质量排序的瓶颈；DexReach 优先验证整条任务轨迹，再比较保留率和载荷。CAMP 对照评测的是固定边界条件下的规划查询，不能用它推断自主抓取成功率。

## 局限与风险

真机不是同规模多物体统计；几何重建、摩擦、扰动与可观测性设定构成边界。LP 的载荷可行性和 CBF 的模型约束满足不等于整套系统对异常、旁人或未建模事故具有安全保证。

## 结论

抓取要从“手能握住”推进到“机械臂在真实执行构型下能承载并走完整条搬运链”；不同计算平台的 RTT 和规划成本都要独立核算。

## 关联页面

- [抓取位姿估计](../methods/grasp-pose-estimation.md)
- [轨迹优化](../methods/trajectory-optimization.md)
- [双臂操作](../tasks/bimanual-manipulation.md)
- [GraspKit 对照谱系](./graspkit.md)

## 参考来源

- [一手来源归档](../../sources/papers/dexreach-arxiv-2612-17331.md)
- [原文 HTML v1](https://arxiv.org/html/2612.17331v1) · [PDF v1](https://arxiv.org/pdf/2612.17331v1) · [作者项目主页](https://clintonenwerem.com/dexreach/)
- **机构**：University of Maryland, College Park。

## 推荐继续阅读

先对照归档中的原文小节和评测表，再沿关联页面比较可替换的技术组件；不要用展示视频代替实验协议。

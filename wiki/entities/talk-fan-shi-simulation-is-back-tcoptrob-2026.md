---
type: entity
status: complete
updated: 2026-12-12
project_id: talk-fan-shi-simulation-is-back-tcoptrob-2026
institutions: [nus]
tags: [seminar, simulation, deformable, contact-rich, manipulation, sim2real]
summary: "Fan Shi 的 IEEE RAS TCOptRob 讲座：扩展柔性物体长程操作需要分别解决接触物理保真、任务覆盖和进度奖励；分别讨论训练数据、推理优化和策略后训练。"
original:
  - ../../sources/videos/tcoptrob-fan-shi-simulation-is-back-2026-12-03.md
sources:
  - ../../sources/videos/tcoptrob-fan-shi-simulation-is-back-2026-12-03.md
related:
  - ../concepts/contact-rich-manipulation.md
  - ../methods/robot-simulation-integration.md
  - ../tasks/loco-manipulation.md
  - ./paper-rarm-confidence-gated-progress-reward.md
---

# Simulation Is Back: Scaling Contact-Rich, Long-Horizon Manipulation｜仿真回归：扩展接触密集型长程操作

## 一句话定义

Fan Shi（新加坡国立大学）在 2026 年 12 月 3 日的 IEEE RAS TCOptRob 讲座中，用可变形物体操作解释为什么加快仿真还不够：接触要可信、任务要多样、策略还要看得出自己有没有进展。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RGB-D | RGB and Depth | 相机同时提供颜色与深度；折布训练例中学生使用深度和本体状态。 |
| MPPI | Model Predictive Path Integral | 对多个候选动作在线滚动预测，再根据代价改进动作。 |
| RARM | Reference-Anchored Reward Model | 以成功示范为参照、带置信度门控的进度奖励。 |
| SILR | Simulator-in-the-Loop Refinement | 仿真器参与测试时动作细化，不等同于离线仿真训练。 |

## 为什么重要

腿足强化学习里常用的速度跟踪奖励，在许多操作任务中没有自然的对应物：叠衣服是否完成可以判定，但任意中间褶皱到底算进步还是退步，很难靠一个手写标量描述。讲座还指出，同一个仿真器可以为训练生成数据、为部署预测候选后果、为验证寻找失败案例，但三个用途对保真和延迟的要求不同。

## 核心原理

下面是对讲座技术线索的整理，并非一套已经开源实现的统一系统。三个阶段的输入和验收不能互换。

```mermaid
flowchart TD
    A["稀缺真机观测与任务要求"] --> B["可交互资产、接触参数和任务扰动"]
    B --> C["GPU 并行仿真：特权状态教师"]
    C --> D["深度与本体状态学生策略"]
    D --> E["基线动作"]
    F["在线 RGB 观测"] --> G["估计布料状态"]
    E --> H["以基线为先验，MPPI 比较模拟轨迹"]
    G --> H
    H --> I["选择执行动作并重新观测"]
    J["成功示范与机器人当前片段"] --> K["估计进度并按置信度抑制误报"]
    K --> L["为长程策略后训练提供奖励"]
```

| 问题 | 讲座中的回答 | 不可混用的证据 |
| --- | --- | --- |
| 物理是否足够可信？ | [07:29–20:50](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=449s)：从多个接触、抓取滑脱和衣物物性扰动生成可用训练分布。教师看特权状态；真机学生看深度与本体状态。 | 讲者提到约 15 分钟训练的是当时的折布展示，不是所有服装、硬件或评测协议的统一耗时。 |
| 什么时候需要在线修正？ | [20:57–24:35](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=1257s)：先从 RGB 重建可模拟的衣物状态，再围绕基础策略运行并行 MPPI rollout。 | 推理规划要额外付出状态估计和求解的时延，训练吞吐不等于真机控制频率。 |
| 任务和学习信号如何扩展？ | [29:23](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=1763s) 区分外观重建、交互资产与物理对齐；[40:36](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=2436s) 讨论对照人类片段估计进度，用置信度压低失败轨迹的假进展。 | 奖励曲线更平稳不等于接触安全，也不替代终态成功验证。 |

## 工程实践

- **拆开验证：** 用细小摩擦变化和抓取滑脱检查仿真是否保留关键接触；用不同材质与初始褶皱，单独测起步成功、失败恢复和整任务成功。
- **同预算做比较：** 先固定同一基础策略，对照是否启用 MPPI；分别报告状态恢复、rollout 与总执行延迟。比较奖励模型时，用同一批失败回合查错误上升的进度。
- **找实现按项目分开：** [FLASH 论文](https://arxiv.org/abs/2604.17513)、[SILR 项目页](https://silr-cloth.github.io/)及 [RARM 论文](https://arxiv.org/abs/2606.22027)各自有方法与评测；不要把一次讲座的口述数字移入另一篇论文的表格。

## 源码运行时序图

不适用：这是讲座节点，没有与全场内容一一对应的统一源码或入口。单项研究的代码状态、可运行范围与协议以各自项目为准。

## 局限与风险

回放没有给出适用于整场内容的统一硬件、成功判据或对照协议。自动字幕中的缩写用官方材料核对，未发布的幻灯片和图中的细节没有据此补写。[52:12 问答](https://www.youtube.com/watch?v=D9NWeXDxkxg&t=3132s)把物理仿真也视为预测下一状态的世界模型之一；画面的真实感不能替代对摩擦、接触和材料动力学的独立验证。

## 关联页面

- [接触密集操作](../concepts/contact-rich-manipulation.md)
- [机器人仿真环境集成](../methods/robot-simulation-integration.md)
- [移动与操作的全身协调](../tasks/loco-manipulation.md)
- [RARM：置信度门控的进度奖励](./paper-rarm-confidence-gated-progress-reward.md)

## 参考来源

- [原始录像与章节核对归档](../../sources/videos/tcoptrob-fan-shi-simulation-is-back-2026-12-03.md)
- [IEEE RAS TCOptRob 研讨系列](https://www.tcoptrob.org/seminars/#line-up-and-video-links)
- [主办方录像](https://www.youtube.com/watch?v=D9NWeXDxkxg)
- [NUS Human-Centered Robotic Lab](https://nus-hcrl.github.io/)

## 推荐继续阅读

先看回放 14:19 的教师—学生训练，再对照 20:57 的仿真在环修正。两者都用仿真，但前者在交付策略前生成监督数据，后者在部署过程中评估候选动作。

---
type: entity
project_id: joyai-embodied-ai
project: https://research.joyai.com/team/embodied-ai
tags: [company, jd, embodied-ai, vla, egocentric, real2sim, vln]
status: complete
updated: 2026-12-21
summary: "京东探索研究院具身智能团队用 EgoLive 记录人类操作，用 JoyAI-Sim 检查轨迹和评测策略，用 JoyAI-RA 学习操作。另有两项导航研究分别处理状态漂移和偏航纠正。"
original:
  - ../../sources/sites/joyai-embodied-ai.md
sources:
  - ../../sources/sites/joyai-embodied-ai.md
  - ../../sources/sites/egolive.md
  - ../../sources/sites/joyai-sim.md
  - ../../sources/papers/joyai-sim-arxiv-2606-16776.md
  - ../../sources/papers/joyai-ra-01-arxiv-2604-20100.md
  - ../../sources/papers/joyai_ra_05_arxiv_2608_05674.md
  - ../../sources/papers/dual-anchoring-arxiv-2604-17473.md
  - ../../sources/papers/jop-vln-arxiv-2607-13461.md
related:
  - ./paper-ego-02-egolive.md
  - ./paper-joyai-sim.md
  - ./paper-sa-2604-13863-joyai-ra-0-1-a-foundation-model-for-robotic-auto.md
  - ./paper-joyai-ra-05.md
  - ./paper-dual-anchoring.md
  - ./paper-joint-on-off-vln.md
  - ../methods/vla.md
  - ../tasks/vision-language-navigation.md
  - ../comparisons/robot-foundation-model-company-paths-2026.md
---

# 京东探索研究院（JoyAI）具身智能团队

## 一句话定义

京东探索研究院的具身智能团队研究如何把人类示范转成机器人能执行的动作，并在视觉语言导航中训练机器人识别进度、纠正偏航。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 结合画面和指令预测机器人动作 |
| VLWA | Vision-Language-World-Action | 在动作预测中引入世界模型学到的动态信息 |
| VLN | Vision-and-Language Navigation | 根据沿途观测和语言指令找到目的地 |

## 为什么重要

人能把瓶子放上架子，机器人在同一位置却可能够不到。即使机械臂能到达，夹爪也可能在接近时撞上隔板。评估这类迁移需要分别回答三个问题：**人做了什么、目标机器人能否做到、学到的策略在新布局下能否独立完成**。

| 核心信息 | 内容 |
|---|---|
| 机构 | 京东探索研究院（Joy Future Academy, JD），Embodied AI 团队 |
| 研究范围 | [团队官网](https://research.joyai.com/team/embodied-ai)的三项进展和五篇精选论文，另补同系列 JoyAI-RA 0.5 |
| 版本 | 截至 2026-12-21。官网 JoyAI-RA 技术报告指向 0.1，0.5 有独立报告 |

## 核心机制

| 要解决的问题 | 研究入口 | 可核对的输出 |
|---|---|---|
| 人怎样操作？ | [EgoLive](./paper-ego-02-egolive.md) | 同步记录双目视频，标出手部轨迹、深度与分段指令。 |
| 轨迹可执行吗？ | [JoyAI-Sim](./paper-joyai-sim.md) | 按关节限位、碰撞和接触条件筛选仿真轨迹。 |
| 如何学动作？ | [JoyAI-RA 0.1](./paper-sa-2604-13863-joyai-ra-0-1-a-foundation-model-for-robotic-auto.md) | 对齐人手、仿真和真机动作，屏蔽本体缺少的自由度。 |
| 视频缺少动作标签呢？ | [JoyAI-RA 0.5](./paper-joyai-ra-05.md) | 从视频学习隐式动作线索，用可靠轨迹监督显式动作。 |

## 流程总览

```mermaid
flowchart TD
    Ego["EgoLive 第一视角示范"] --> Hand["估计手部轨迹并重定向"]
    Hand --> Align["JoyAI-RA 0.1 统一动作表示"]
    Log["仿真与真机轨迹"] --> Align
    Align --> Action["按目标本体生成动作块"]
    Human["人类示范与场景线索"] --> Check["JoyAI-Sim 本体适配与可行性检查"]
    Check --> Samples["机器人视角图像与动作标注"]
    Task["真机任务、相机与成功条件"] --> Twin["校准数字孪生"]
    Twin --> Eval["仿真筛选策略，再用真机抽检"]
```

图中分列官网确认的训练和仿真流程。JoyAI-RA 0.1 报告明确使用 EgoLive，文中还列出多个仿真数据源，不能把全部训练轨迹归给 JoyAI-Sim。

## 工程实践

**操作评测要区分回放与闭环。** 给仿真器重放同一段动作，检查物体最后放在哪里，主要验证环境能否重现结果。把不同策略放进仿真器，让它们根据每一步新观测继续决策，再比较真机排名，才能判断能否用仿真筛选模型。JoyAI-Sim 在桌面整理中分别报告约 90% 的放置结果一致率和 0.78 的检查点排名相关系数（Spearman）。

**导航出错先看偏离发生的时刻。** 如果常在相似路口提前转弯，可参考联合研究 [Dual-Anchoring](./paper-dual-anchoring.md)，检查模型记住了哪个地标、认为已完成哪段指令。如果偏航后一直无法回到路线，可参考 [JOP-VLN](./paper-joint-on-off-vln.md)，对策略实际到过的位置补专家动作，在模型最不确定的状态比较多种走法。这两项工作分别研究导航状态和训练样本，并未证明它们是 JoyAI-RA 的控制模块。

## 局限与开放范围

- **数据。** EgoLive 首篇报告覆盖 1,680 小时。JoyAI-RA 0.5 报告使用超过 20,000 小时的自采 EgoLive，两者规模口径不同。官网的[数据商城](https://robotdata-market.jdcloud.com/console/market)需登录，未核实可下载范围与许可。
- **仿真与模型。** [京东云教程](https://docs.jdcloud.com/cn/jdaip/JoyAI-Sim-evaluation-practice)需要挂载评测资产，快速示例使用 LDA-1B。核查的项目页未提供 JoyAI-RA 两版的训练代码或权重。
- **导航。** Dual-Anchoring 承诺发布代码与数据，JOP-VLN 的公开仓库仅有展示材料。两篇的 Go2 示例均缺少多轮真机成功率。

## 源码运行时序图

**不适用**。团队主页汇集多个独立项目，没有统一的可运行入口。公开教程给出了云端命令，未公开挂载资产中完整的评测实现。各论文的实现与复现条件见独立详情。

## 关联页面

- [VLA 方法](../methods/vla.md)与[具身数据纵深路线](../../roadmap/depth-embodied-data.md)可用来核对视频、动作和目标本体之间的接口。
- [视觉语言导航](../tasks/vision-language-navigation.md)与[导航纵深路线](../../roadmap/depth-navigation.md)介绍路径效率和未见场景评测。
- [公司技术路线对照](../comparisons/robot-foundation-model-company-paths-2026.md)按研究目标和公开资源比较各团队。

## 参考来源

- [京东探索研究院官网、首版日期与云评测教程](../../sources/sites/joyai-embodied-ai.md)
- [EgoLive 数据获取](../../sources/sites/egolive.md) · [JoyAI-Sim 项目站](../../sources/sites/joyai-sim.md) · [仿真评测记录](../../sources/papers/joyai-sim-arxiv-2606-16776.md)
- [JoyAI-RA 0.1](../../sources/papers/joyai-ra-01-arxiv-2604-20100.md) · [JoyAI-RA 0.5](../../sources/papers/joyai_ra_05_arxiv_2608_05674.md)
- [Dual-Anchoring](../../sources/papers/dual-anchoring-arxiv-2604-17473.md) · [JOP-VLN](../../sources/papers/jop-vln-arxiv-2607-13461.md)

## 推荐继续阅读

从[官网 JoyAI-Sim 双向转换示例](https://research.joyai.com/joyai-sim)看哪些动作需要过滤，再对照 [JoyAI-RA 0.5 的人类视频消融](https://joyai-ra-05.github.io/)判断哪些视频还能提供训练信号。

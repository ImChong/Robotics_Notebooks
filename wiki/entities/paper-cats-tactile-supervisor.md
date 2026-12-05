---
type: entity
project_id: cats-tactile-supervisor
arxiv: "2611.38632"
project: https://iairplane.github.io/tactile_agent_page/
tags: [paper, hku, tactile, agentic, manipulation, contact-rich]
status: complete
updated: 2026-12-05
summary: "CaTS 从单条人类 RGB-D 示范提取任务阶段，编译带触觉监督的本地程序；执行时用固定物理触觉表征选取有界响应、切换阶段，不再回调基础模型。"
original:
  - ../../sources/papers/cats_arxiv_2611_38632.md
sources:
  - ../../sources/papers/cats_arxiv_2611_38632.md
  - ../../sources/sites/cats-tactile-supervisor.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/tactile-impedance-control.md
  - ../tasks/manipulation.md
  - ./paper-contact-harness.md
---

# Code as Tactile Supervisor · CaTS：把示范与触觉监督编译成机器人程序

## 一句话定义

CaTS 把一条 RGB-D 示范改编为机器人阶段计划，把触觉反馈规则编译进本地程序，用接触证据选择小幅修正或确认阶段完成。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CaTS | Code as Tactile Supervisor | 用程序实现分阶段的触觉监督 |
| CaP | Code as Policy | 让智能体生成可执行的机器人策略程序 |
| RGB-D | Red, Green, Blue and Depth | 姿态恢复用到的彩色与深度视频 |
| TCP | Tool Center Point | 控制末端工具位姿和运动的参考点 |

## 为什么重要

示范擅长提供动作顺序和意图，却不一定显示盖子是否啮合、杯子是否只夹到一个。原始触觉信号很丰富，但让基础模型逐帧判读成本高。CaTS 将示范、物理接触表征和每阶段的决策规则拆开，便于单独查验错在输入、接触解释还是状态转移。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 香港大学（HKU）、ViTai Robotics |
| 作者 | Zhuoran Li、Yizhe Wu、Rui Li、Hao Ma、Yi Ma |
| 论文 | arXiv:2611.38632v1，2026-11-28 |
| 设备 | Franka Research 3、ViTai GF220 指端视触觉、RealSense D435；仿真为 UniVTAC 与 NeoSim |
| 开放资源 | 论文、项目页与视频可读；官方项目页代码按钮为 soon，未核实公开实现、完整实验数据或项目权重 |

## 核心机制与技术路线

1. **从人类示范提取阶段，不逐帧复演。** 并行跟踪手与物体，以手相对目标的运动与接触几何分割阶段；随后依据当前目标物、场景和夹爪形态调整抓取、插入绕障路径或拆分复合步骤。
2. **把触觉分三层。** L1 是原始触觉图像、标点等；L2 定义法向与切向负载、接触斑几何及整体/残差标点移动等共享量；L3 是按阶段合成的监测与反馈条件。规划读的是 L2 定义，执行读的是编码器计算的实际值。
3. **先合成，再在本地执行。** 智能体把每阶段约束、可选有界 TCP/夹爪响应、监督条件与转移逻辑编译为固定程序。程序编译前可验证顺序、观测依赖与 API 范围；执行时用触觉模式、所需视觉、机器人状态和短期执行记忆触发局部响应或换阶段。

```mermaid
flowchart TD
  DEMO["单条 RGB-D 示范"] --> PLAN["手物轨迹、交互关系和阶段提取"]
  SCENE["当前场景、夹爪和任务约束"] --> ADAPT["适配阶段与抓取"]
  PLAN --> ADAPT
  ADAPT --> SYN["编译阶段、监督条件、有界响应和转移"]
  SCHEMA["L2 共享接触模式定义"] --> SYN
  RAW["L1 原始指端触觉"] --> ENC["L2 解析编码与对齐"]
  SYN --> LOCAL["L3 当前阶段监督器"]
  ENC --> LOCAL
  OBS["视觉、机器人状态与执行记忆"] --> LOCAL
  LOCAL --> RESP["有界修正或转移到下一阶段"]
  RESP --> RAW
```

## 源码运行时序图

**不适用。** 项目页只有演示与示意代码，官方实现尚未发布。上图按论文算法与附录绘制，不代表已验证的源码调用。

## 评测与对比

| 口径 | 作者报告 | 解读 |
|---|---|---|
| 六项真机任务 | CaTS 66.7%，同示范 Agent0 + D 21.7%，无示范 Agent0 18.3% | 固定任务与设备下的平均成功率，不是通用真机可靠性 |
| 20 项仿真 | UniVTAC 八项、NeoSim 十二项，CaTS 平均表现优于论文所列对照 | 学习策略的已发表成绩是参考点，不全是同协议复跑 |
| 固定阶段计划的消融，六项任务共 55 回合 | 移除触觉监督里的示范先验后，下一动作准确率 76.9% → 65.1%，阶段成功率 80.0% → 40.0% | 没有移除整个示范阶段计划，不能归因到「是否有示范」的全部收益 |
| Lift Can 跨传感器 | 冻结阶段规则，替换 GS Mini、GF225、Xense WS 的解析适配器，三者在诱导过载测试均恢复 | 只验证一个模拟任务；均提供所需观测，不是零校准换真机传感器 |
| 五项仿真的累计决策延迟 | 一次编译约在 17–25 次反馈后摊平成本，200 次时较逐次调用基础模型低 87.8%–91.6% | 比较含初始编译，不是传感到执行器的闭环频率或整项任务耗时 |

## 结论

CaTS 的贡献是让示范规定「做什么」，可解释触觉规定「何时修正和转移」，而不是训练一个新的端到端触觉策略。

- 把启动编译成本、每次反馈判断和实际控制周期分开测量；反馈很少时不预设一次性编译更快。
- 更换传感器时，先核对无接触参考、坐标、符号和可用信号，再冻结规则对比同一事件；不要拿相对力指标当成标定牛顿数。
- 验证每阶段的观测缺失、动作边界和独立硬件限力；规则校验和论文平均成功率不提供实机安全保证。
- 将接触语义和机器人控制接口分别登记，便于和采用在线语言判断的 Contact Harness 做同类比较。

## 工程实践与局限

- 真机 GF220 的形变、标点运动及力矩相关模式提供方向与相对变化；论文不假定它们给出校准后的绝对牛顿和牛米。
- 仿真特权状态不进入编码、合成或反馈动作选择；仅在评测端用于事件/结果标注。现有试验传感器都提供所需观测，缺失模式的回退未验证。
- 人提供单条示范并在回合间复位；论文没有提供全程无人复位或跨任意传感器、任意任务迁移的证据。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)：对照上线继续调用语言模型与只执行本地监督程序。
- [触觉阻抗控制](../methods/tactile-impedance-control.md)：区分接触状态判据与实际快环控制器。
- [机器人操作任务](../tasks/manipulation.md)：联看示范、状态转移及接触反馈。
- [Contact Harness](./paper-contact-harness.md)：对照多模态慢环判断与本地柔顺快环。
- [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md)：Stage 3 的接触反馈案例。

## 参考来源

- [arXiv v1 论文归档](../../sources/papers/cats_arxiv_2611_38632.md)
- [CaTS 官方项目页核查](../../sources/sites/cats-tactile-supervisor.md)

## 推荐继续阅读

- [CaTS 论文全文（HTML）](https://arxiv.org/html/2611.38632v1)：§3、图 4–6 与附录 B–G。
- [CaTS 官方演示](https://iairplane.github.io/tactile_agent_page/#video)：看实际场景如何由触觉判据触发响应。

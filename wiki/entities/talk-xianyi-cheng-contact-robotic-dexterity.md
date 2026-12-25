---
type: entity
status: complete
updated: 2026-12-25
project_id: talk-xianyi-cheng-contact-robotic-dexterity-2026
project: https://src.stanford.edu/src-events/bot4nbr3a8ykux3lkkyvea47c9dmt0-3r4ac-jymyn-yef4t-34mft-2m575-r7k3h-6lyd5-9wygr-5rsgw-ebgam-j6f9n-etrwc-4hkjc-r895c-b9rnj-c95ky-ghdmp-fdhe3-d85sj
tags: [seminar, contact-rich, dexterity, compliance, force-control, humanoid, duke]
summary: "Xianyi Cheng 的 Stanford Robotics Seminar 从接触模式、方向柔顺、外在灵巧性和主动收缩不确定性解释机器人灵巧操作的挑战与路线。"
original:
  - ../../sources/videos/stanford-xianyi-cheng-contact-robotic-dexterity-2026-11-06.md
sources:
  - ../../sources/videos/stanford-xianyi-cheng-contact-robotic-dexterity-2026-11-06.md
related:
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/hybrid-force-position-control.md
  - ../tasks/manipulation.md
  - ../tasks/loco-manipulation.md
  - ./paper-ceer2-directional-compliance.md
  - ./paper-robustness-robotic-manipulation-survey.md
---

# Contact: The Problem and the Path to Robotic Dexterity｜接触：机器人灵巧性的难题与路径

## 一句话定义

与其把接触仅仅当作碰撞与扰动，讲者主张把它作为规划的结构、控制的约束、机械设计的资源以及减少不确定性的手段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RRT | Rapidly-exploring Random Tree | 用接触模式引导随机树探索，不盲采低维可行流形。 |
| HFVC | Hybrid Force-Velocity Control | 在不同任务方向上选择力和速度控制。 |
| RL | Reinforcement Learning | 用于手部技能、指级力反馈及柔顺残差策略。 |
| EE | End Effector | 末端执行器，可分别指定多个方向的柔顺行为。 |
| WBC | Whole-Body Control | 通过全身协调实现末端与根部动作。 |
| RCC | Remote Center of Compliance | 利用机械柔顺自动减小插装对齐误差。 |

## 核心信息

| 属性 | 内容 |
| --- | --- |
| 讲者、机构 | Xianyi Cheng，杜克大学（Duke University）DexLab |
| 场次 | Stanford Robotics Seminar ENGR319，2026-11-06；Stanford Online 2026-12-23 发布 |
| 官方入口 | [活动页](https://src.stanford.edu/src-events/bot4nbr3a8ykux3lkkyvea47c9dmt0-3r4ac-jymyn-yef4t-34mft-2m575-r7k3h-6lyd5-9wygr-5rsgw-ebgam-j6f9n-etrwc-4hkjc-r895c-b9rnj-c95ky-ghdmp-fdhe3-d85sj)，[完整录像（70:56）](https://www.youtube.com/watch?v=zWkOAev1W7w) |
| 原文核查 | 完整英语字幕 00:10–1:10:49，包括问答；未获取独立 slides，未逐帧审读图表 |
| 资料性质 | 研究观点、既有研究与进行中方向的讲座，不是单篇论文或统一开源控制器 |

## 为什么重要

插销轻微偏位可能从自由运动突然变成单侧碰撞或卡死；在这种情况下，单纯增加位置跟踪增益、更多视觉数据或更大的动作模型都不直接解决力和运动的可行性。关键是知道当前在什么接触模式、力可沿什么方向施加、发生偏差时控制器如何让步，以及如何利用环境主动让状态更确定。

## 流程总览

下图为讲者四个研究方向的工程化关系整理，不是论文中的统一可运行算法；箭头表示可能的互补关系。

```mermaid
flowchart TD
    A["接触几何、摩擦与任务目标"] --> B["接触模式枚举：粘着、滑移、分离"]
    B --> C["可行速度与力约束"]
    C --> D["规划接触序列与抓取点"]
    E["环境支撑、工具、重力"] --> D
    D --> F["柔顺执行：选择力控与速度方向"]
    G["本体感觉与接触反馈"] --> F
    F --> H["接触导向状态收敛与扰动恢复"]
    H --> I["状态误差、峰值力、终态与失败记录"]
    I --> B
```

## 核心原理

### 1. 用接触结构规划，而非盲目采样

[06:48–19:31](https://www.youtube.com/watch?v=zWkOAev1W7w&t=408s)：物体运动可以分解成粘、滑、分离及其组合。固定模式给出局部运动/力约束；在刚体点接触、多面体近似摩擦条件下，非穿透约束可写成 `J_n v ≥ 0`，相应半空间的交构成速度可行锥；模式对应其不同面及切向约束。用模式先筛可行速度和力，再拼接动作，可以找到推滑、枢转与重新布置指尖等动作，不要求预定义所有技能。讲者所述枚举复杂度是接触点数的多项式、有效自由度的指数关系；二维准静态规划的概率完备性不意味着任意高维、实时或动态任务均可解。

[22:11–31:00](https://www.youtube.com/watch?v=zWkOAev1W7w&t=1331s)：点接触在复杂网格和真实形变上可能跳变；正在尝试从高保真仿真学习局部接触约束，再交给数值求解、枚举和控制。另一条支线是从人的抓取示范获得先验，优化力闭合抓取，构造三阶段（抓取前、抓取、抓取后）技能库以训练 RL。

### 2. 把方向柔顺当作控制接口

[31:03–38:55](https://www.youtube.com/watch?v=zWkOAev1W7w&t=1863s)：不是全方向统一变软。在桌面擦拭时，法向可以力控、切向仍需轨迹控制；阻抗、导纳、机械 RCC 和混合力速度控制都是不同实现。仿真策略上真机后，可开启单指柔顺，让人工物理修正失误手指而其他手指继续执行，采集成功与纠正轨迹、真实触觉力用于力条件策略。

[39:01–46:36](https://www.youtube.com/watch?v=zWkOAev1W7w&t=2341s)：与 [CEER2](./paper-ceer2-directional-compliance.md) 对照，可将末端 xyz 方向的刚度和根部随力/抗扰能力分别参数化。讲者描述固定全身跟踪层加残差柔顺策略，以及可组合的低、中、高末端方向刚度和根部低/高阻尼或抗扰模式；展示书写、协作搬运。从本体历史估计交互力不等于传感器直接测量。近似柔顺可能已够用、柔顺参数跨任务共享是经验观察，不是证明了稳定性或安全性。

### 3. 外在灵巧性：用工具和环境减少手内部自由度负担

[46:44–54:31](https://www.youtube.com/watch?v=zWkOAev1W7w&t=2804s)：桌面、货架、重力和外部接触可帮助推、转、重新抓取；不是所有任务都需要高自由度仿人手。用 [Any-ttach](https://any-ttach.github.io/) 的被动模块更换机制复用单自由度夹爪，让工具承接部分机械复杂性。用工具坐标进行人类示教映射有助于减少跨手型运动学差异，但讲座中的部分展示仍依赖运动规划和示范回放；不能据此判定长任务已经通用自主。

### 4. 接触本身可以减少状态不确定性

[54:34–1:00:49](https://www.youtube.com/watch?v=zWkOAev1W7w&t=3274s)：托盘倾斜可利用约束将多个初始姿态收敛到较少目标姿态；插装时，柔顺可以增大几何误差的可恢复范围。受约束势能的局部极小可对应稳定平衡；在刚体重力场下可用质心高度估计势能，逃逸能量余量还可作为特定配置的鲁棒性指标。需要检查扰动是否真的收缩状态分布，是否仍有滑脱、卡死或过力的失败模式，不应只测背景和视觉变化。

## 工程实践

- **控制层级：** 接触枚举和路径规划在讲座问答中明确为预规划，生成计划耗时数秒至约一分钟，不应直接放到实时控制线程。将计划作为目标，快速的下层控制使用新鲜反馈；讲座未给出统一的控制频率、关节数量或观测向量。
- **实机验收（工程建议，非讲座实验）：** 对同一桌面擦拭/协作搬运任务，固定初始状态、载荷、控制与传感时序，分别比较刚性基线、方向柔顺、方向柔顺加环境辅助；记录法向力峰值、切向误差、扰动恢复、终态成功率及中止。把一部分物体几何和摩擦留给 OOD 验证。
- **机器人手选型：** 明确是需要手内转动，还是可以通过桌面、工具更换或双臂配合完成；分别计入换装时间、抓取失败与工具/夹爪负载边界。
- **数据与物理约束结合：** 问答提及用 LLM 估计工具使用时可能施加的 wrench 作为训练先验，不等于精确力测量；需要用真实受力校准并拒绝危险的估计。

## 源码运行时序图

不适用：一个讲座覆盖多个既有研究以及未完成原型，无统一训练、推理或真机程序。各项目按其论文、版本和开放入口独立核验，不能把讲座图当作实际代码调用链。

## 局限与风险

- 自动字幕不能替代图中参数和论文协议。没有独立 slides，亦无整场统一数据集或成功率；神经接触原语与工具接触序列等仍在探索中。
- [1:03:05–1:05:38](https://www.youtube.com/watch?v=zWkOAev1W7w&t=3785s) 问答明确预规划延迟、手部可行运动和布/绳等高自由度形变局限；不能把准静态刚体假设泛化到软体控制。
- [1:07:18–1:10:49](https://www.youtube.com/watch?v=zWkOAev1W7w&t=4038s) 讨论脆弱物体的力安全区和低摩擦约束。方向柔顺可能改善适应性，不意味着未经验证的碰撞安全保证。

## 结论

接触结构和柔顺是可以与学习方法组合的工程约束，而非必须在数据驱动和模型驱动之间二选一。优先把「接触模式是否合理」「给定模式里力是否可行」「失败能否恢复」拆成可测指标，再决定规划、控制或训练各负责什么。

## 关联页面

- [接触丰富的操作任务](../concepts/contact-rich-manipulation.md)
- [力位混合控制](../concepts/hybrid-force-position-control.md)
- [机器人操作](../tasks/manipulation.md)
- [移动操作](../tasks/loco-manipulation.md)
- [CEER2：方向可调的人形末端与根部柔顺](./paper-ceer2-directional-compliance.md)
- [机器人操作鲁棒性综述](./paper-robustness-robotic-manipulation-survey.md)
- [接触丰富操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [原始录像章节与核对归档](../../sources/videos/stanford-xianyi-cheng-contact-robotic-dexterity-2026-11-06.md)
- [Stanford Online 完整录像](https://www.youtube.com/watch?v=zWkOAev1W7w)
- [Stanford Robotics Seminar 官方议程](https://stanfordasl.github.io/robotics_seminar/)
- [DexLab 官方出版物](https://robotdexteritylab.com/publications/)
- [Any-ttach 项目页](https://any-ttach.github.io/)

## 推荐继续阅读

先看 06:48 的接触模式与约束，再看 39:01 的柔顺接口和 1:03:05 的预规划延迟问答，最后读 CEER2 的独立详情及实验；硬件设计路线可对照 46:44 的外在灵巧性。

---
type: entity
project_id: interharness
arxiv: "2612.29980"
project: https://zhuyf456.github.io/InterHarness/
dataset: https://huggingface.co/datasets/yufeizhu/InterHarness
tags: [paper, agentic, humanoid, loco-manipulation, synthetic-data, noitom, shanghaitech, hkust, hkust-gz, sjtu, hku]
status: complete
updated: 2026-12-29
original:
  - ../../sources/papers/interharness-arxiv-2612-29980.md
sources:
  - ../../sources/papers/interharness-arxiv-2612-29980.md
  - ../../sources/sites/interharness-project.md
  - ../../sources/datasets/interharness-g1-revo2.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/robot-agent-harness.md
summary: "InterHarness 让编码智能体组合目标机体原生技能，在仿真中合成灵巧移动操作轨迹；视觉评审意见变为可执行检查。论文 G1 总生成量超过 70h，公开 G1 运动学子集 57.9h，完整生成管线未公开。"
---

# InterHarness：用编码智能体合成人形灵巧移动操作数据 | Agentic Synthesis of Diverse Dexterous Humanoid Loco-Manipulation

## 一句话定义

基于目标机器人自己的几何、抓取、运动学与跟踪器，用编码代理编写任务程序并自动验收轨迹。这里的产物是训练数据，不是直接操纵真机的智能体。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VLM | Vision-Language Model | 观察渲染回放的独立评审 |
| SMPL-X | SMPL eXpressive | 参数化人体，不是实体机器人 |
| UMR | Unified Motion Retargeting | 接触感知重定向基线 |
| IK | Inverse Kinematics | 依据目标腕/脚位姿规划关节 |
| ZMP | Zero Moment Point | 部分运动学姿态的支撑检查指标 |

## 为什么重要

人体动作重定向可以迁移姿态，却不自动满足不同尺寸手部的接触、可达和支撑条件。InterHarness 在目标本体上生成动作，并把技能、检查及其诊断一起复用。这里“不需要任务示范”并不表示运动基座无人体数据：稀疏跟踪器仍从 BONES-SEED 学习。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | Noitom Robotics（诺亦腾）、上海科技大学、香港科技大学、香港科技大学（广州）、上海交通大学、香港大学 |
| 论文 | arXiv:2612.29980v1，2026-12-18 |
| 形体 | G1 + 六自由度 Revo2、H2 + 22 自由度 Sharpa Wave、SMPL-X + MANO |
| 输出 | 身体、手指和物体随时间的运动学轨迹；可另行渲染视觉数据 |
| 开放 | 论文、G1 子集数据、回放脚本公开；完整生成代码、跟踪器权重未公开确认 |

## 核心原理

- **Tool I 抓取锚点。** 候选抓取在独立浮动手的 MuJoCo 场景测试闭指与保持，位移 ≤1 cm，承受 12 cm 提升及 1.5g、31° 倾斜、摇晃。稳定后重新记录物体参考系的腕锚点。
- **Tool II 稀疏全身跟踪。** 每种形体训练独立跟踪器，先 SuperMimic 全参考教师，再按 AnyBody 方案蒸馏；跟踪器由躯干、双腕的位姿与双踝位置控制。平地脚偏差由对齐骨盆路径和腿部 IK 修正；楼梯用限幅弹簧阻尼力协助。深蹲、坐和多数手臂动作运动学规划，持物刚性跟随手。
- **技能程序及验收。** 任务程序由场景采样、带参数技能序列、目标与验收条件组成；每个技能传递终态及物体状态给下一技能。检查记录最坏值及对应帧/关节或接触对。
- **Critic → check。** 独立视觉评审或人指出回放缺陷，编码代理实现对应数值检测、用历史合格回放校准阈值、修订程序并加入共享检查库。以后任务继承技能和检查，合格程序可无人批量采样。
- **视觉扩增。** 将最小场景生成的轨迹放进 iTHOR 室内布局，Blender Cycles 渲染头部及第三人称 RGB，不重新规划/仿真跟踪。这是外观扩增，不代表新环境动力学验证。

```mermaid
flowchart LR
    A["任务语言、场景采样和目标机体"] --> B["编码代理：编写参数化技能程序"]
    K["可复用技能库与已积累检查"] --> B
    G["Tool I：物理筛选的抓取锚点"] --> D["目标机体技能规划及组合"]
    B --> D
    T["Tool II：每本体稀疏跟踪器"] --> D
    D --> E["轨迹：身体 / 手 / 物体"]
    E --> F["任务、接触、足部、关节与力矩检查"]
    E --> V["渲染回放与独立评审"]
    V --> C["将自然语言缺陷实现为数值检查"]
    C --> K
    F -->|"失败与具体诊断"| B
    F -->|"通过"| S["保留轨迹并跨布局批量生成"]
    S --> R["室内场景回放与 RGB 渲染"]
```

## 评测与条件

原文表 2 用统一几何评估器在 30 Hz 比较同样物体网格（排除镜像）；穿透为手进入物体超过 2 mm 的帧，浮空为运输时全身距物体大于 5 mm 的帧。G1/H2 对照是 UMR（扩展至手指），SMPL-X 对照原始人体动捕。

| 本体 / 物体来源 | 穿透率基线 → 本法 | 浮空率基线 → 本法 |
| --- | ---: | ---: |
| G1 / GRAB | 45.5% → 0.5% | 10.4% → 0% |
| G1 / OMOMO | 29.6% → 0.9% | 34.9% → 1.0% |
| H2 / GRAB | 46.7% → 0.7% | 12.3% → 0% |
| H2 / OMOMO | 30.5% → 0.8% | 33.0% → 1.0% |
| SMPL-X / GRAB | 52.4% → 23.4% | 0.6% → 0% |
| SMPL-X / OMOMO | 30.8% → 22.7% | 11.4% → 0% |

低于 1% 的穿透结论仅 G1/H2。作者保留的合成轨迹经过与这些指标相关的检查，基线未经相同筛选，因此不能把差异全部归因于跟踪器。

一周写 60+ 程序，最长三间房拖地演示 190 s；G1 核心 8,171 条、171 sets、73 物体、54.3h，含楼梯/深姿态/多房任务总量 >70h。等时长对照的运动多样性 GRAB 0.82→0.86、OMOMO 0.81→0.85；后者每物体不同抓取 10→9。独立盲审 SMPL-X 人体相似度 5→4.8/4.5。六批开发中评审错判率 24→8%、14→4%；首次通过率 88→98%、56→72%，**只统计最终保留的轨迹，是上界**，不等于全部生成尝试或机器人任务成功率。

### 公开数据与实测边界（2026-12-29）

固定 HF revision 收录 184 sets、8717 条、57.9369h；29 个身体关节、11 个存储手关节/侧（Revo2 有耦合，不是 11 个独立驱动）。50 FPS 数据时间步与论文 30 Hz 统一评估器分开。实际完整 CSV 清点、抽样一个 NPZ 3562 帧：关节/位置数组形状和 LFS SHA256 检查通过。数据为运动学回放，1140 条记录越过关节范围（179 >0.01 rad）；705 条耦合偏差 >0.02 rad。未提供 H2/SMPL-X 数据、全部 >70h 或力反馈记录。数据许可证 TODO。

## 源码运行时序图

以下只对应 HF 数据集公开的 `play.py`（固定 [源码](https://huggingface.co/datasets/yufeizhu/InterHarness/blob/2b19052d032086a9a35b487ee43868ed4da50953/play.py)），**不对应尚未发布的生成 Harness**。

```mermaid
sequenceDiagram
    participant CLI as play.py main
    participant R as Run
    participant B as build
    participant P as Player
    participant M as MuJoCo MjData
    participant V as Viewer / Renderer
    CLI->>P: Player(tree, run id)
    P->>R: 查 index.csv 并读取 NPZ 和 scene JSON
    R->>R: 读取物体网格和刚体/铰链位姿
    P->>B: 从 MJCF、网格和 fixtures 编译模型
    B-->>P: model 与 data
    loop 逐帧
        CLI->>P: set_frame(i)
        P->>M: 根位姿、关节 qpos 和 mocap pose
        P->>M: mj_kinematics
        M-->>V: 姿态回放或渲染
    end
```

原 `play.py` AST 及 quat_mat/hits 函数 4 项 CPU 测试通过；未跑完整 viewer。物体和场景 fixture 关闭碰撞检测，回放不进行动力学 step/equality solve，不构成控制部署。

## 工程实践

例如合成洗衣任务，分别验证取物、搬运、入筒、关门及液体/容器任务边界，不能只看终态图。真实平台需重新验证驱动范围、手部耦合、接触力、平衡与控制裕量。在比较真实示范时统一筛选规则，并同时记录尝试总数、拒绝率、有效小时与控制器依赖。

## 局限与风险

论文研究对象是数据质量而非整体真实机器人任务成功率。抓取候选通过物理测试不等于所有全身片段均动态可执行；回放中的持物刚性附着及楼梯外力辅助、非跟踪深姿态都是边界。风格技能尚不能覆盖，下游学习策略与真机未验证。公开数据许可证未确定；完整合成实现和权重未找到。此前项目页快照和当前论文/数据快照不得混用。

## 结论

值得作为可复用技能与自动质量门控驱动的全身数据生产方法学习，而不是可下载即部署的通用全身策略。

- 先明确动作接口、关节名称、手部耦合、接触时序与任务目标。
- 分开验证抓取物理保持、跟踪器和后续运动学拼合。
- 评估同样筛选条件下的几何质量、全部尝试的通过率和下游真机效果。
- 原型可以先使用公开回放数据核查接口，完整生成器和许可需等待进一步发布。

## 关联页面

- [人形移动操作](../tasks/loco-manipulation.md)：技能需要协调行走、姿态和手物接触。
- [机器人智能体执行框架](../methods/robot-agent-harness.md)：编码代理编写数据程序，不承担实时真机控制。
- [人形移动操作纵深路线](../../roadmap/depth-loco-manipulation.md)：Stage 2 数据入口与合成示范。

## 参考来源

- [论文原文通读与表格核查](../../sources/papers/interharness-arxiv-2612-29980.md)
- [项目页开放范围](../../sources/sites/interharness-project.md)
- [公开数据及回放代码版本核查](../../sources/datasets/interharness-g1-revo2.md)

## 推荐继续阅读

- [arXiv v1](https://arxiv.org/abs/2612.29980v1)、[作者项目页](https://zhuyf456.github.io/InterHarness/)及[数据代码](https://huggingface.co/datasets/yufeizhu/InterHarness)。

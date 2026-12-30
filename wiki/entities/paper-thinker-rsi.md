---
type: entity
project_id: thinker-rsi
tags: [paper, robotics, ubtech, humanoid, rsi, agentic]
status: complete
updated: 2026-12-31
arxiv: "2612.18668"
project: https://thinkercosmos.ubtrobot.com/thinker-rsi/
summary: "S2审查S1预测、S0执行后用实测验证；记忆门控和VLA/WAM更新分立。v4两项RoboDojo 12/20→18/20，Walker C1真机三项3/50→22/50；完整搬篮扫拢仅2/10。"
sources:
  - ../../sources/papers/thinker-rsi-arxiv-2612-18668.md
  - ../../sources/sites/thinker-rsi.md
  - ../../sources/repos/thinker-rsi.md
original:
  - ../../sources/papers/thinker-rsi-arxiv-2612-18668.md
related:
  - ../concepts/recursive-self-improvement.md
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
  - ./paper-thinker-wm-unified-world-model.md
---

# Thinker-RSI：可根据执行经验改进的人形机器人系统 | Thinker-RSI: A Self-Improving Agentic Harness for Humanoid Robot

- **论文（最新 v4）**：[arXiv:2612.18668v4](https://arxiv.org/abs/2612.18668v4) · [PDF](https://arxiv.org/pdf/2612.18668v4)，2026-12-21 修订（初稿 12-11）。
- **团队**：优必选（UBTECH）Thinker Team；核心作者 Xiongwei Zhao、Zihao Mao、Jiyuan Wang、Peng Gao、Yiming Wang。
- **项目页**：[Thinker-RSI](https://thinkercosmos.ubtrobot.com/thinker-rsi/)；[官方预留仓](https://github.com/UBTECH-Robot/Thinker-RSI) 目前只有 Coming soon README，没有可执行实现或权重。不要与独立 Thinker-WM 仓库混淆。

## 一句话定义

把基于观测的高层技能编排和验证、候选动作/未来观测生成以及实时全身执行解耦；用同一执行记录分别更新可复用记忆和底层策略。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RSI | Recursive Self-Improvement | 递归自我改进 |
| HMR | Historical Memory Reuse | 基于证据的历史记忆复用 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| WAM | World Action Model | 世界动作模型 |
| A2V | Action-to-Video | 预测动作导致的未来图像 |
| GMR | General Motion Retargeting | 通用动作重定向 |
| IK | Inverse Kinematics | 逆运动学 |
| TMR | Task-conditioned Motion Reference | 任务条件动作参考 |

## 为什么重要

复盘并更新检查规则不等于更新网络权重，也不等于独立证明改进器本身逐轮变强。Thinker-RSI 明确了两类可继承产物：下一回合使用的 HMR 记忆，以及通过分量和闭环门控的 S1 checkpoint。它同时展示失败回合的实际反馈如何支持修复，但没有证明长期、无人工介入的递归加速。

## 核心原理

```mermaid
flowchart LR
    A["S2 规划子任务、读取 HMR"] --> B["S1 候选动作、预测结果或运动参考"]
    B --> C["S2 选择候选及执行前缀"]
    C --> D["S0 执行并返回实测状态"]
    D --> A
    D --> E["Harness RSI: 审查、复用和修订经验"]
    D --> F["Policy RSI: 数据筛选与模型更新"]
    E --> A
    F --> B
```

### 候选动作与实测闭环

S2 在评审点调用，而非每个控制周期调用；π0.5 提出候选序列，Thinker-WM A2V 在当前观测下对候选序列预测未来 RGB 或 RGB-D；S2 批准候选及前缀长度，必要时重采样、编辑后重预测或换技能。S0 只执行获选前缀，记录实际执行命令及其后的实测观察（中断只保留已执行段）。Figure 5 示意三条24步候选，S2 选择一条并执行24步后复核。预测帧不能充当真实反馈或安全证明。

### 双环改进的接受门控

- **Harness RSI**：HMR 包括任务专用规则、跨任务一般规则、成功子任务多模态记录；每条记录关联任务/布局/决策/步数等出处、实测后果和触发/适用条件。先由原生任务判定成功，再分段检查（例如交接必须观察接收手独立持物）。新经验要求至少两个不同开发布局、支持多于反驳、没有未解争议；一般规则至少两个任务证据。规则变化需重验证，评测批次冻结记忆。
- **Policy RSI**：S2 接管恢复的成功窗口需通过物理效果和动作平滑筛选。RoboDojo 取双臂12维命令、不含夹爪，二阶差分的无穷范数 P95 超过任务/阶段阈值则复审；它不是包含步长归一化的真实关节加速度。VLA 学习已验证成功片段（观测、子任务、实际动作）；WAM 学习成功或失败均可用的时间对齐（观测、真实执行动作、实测后续观测）。只有分量指标与闭环成功率都严格提高才替换该模块，闭环比较时固定另一模型；保留原权重供回退。
- **全身技能路径**：Whole-Body VLA 从图像、本体状态和子任务输出 latent 序列，经 tracker decoder 得到臂/腰/腿关节参考，SONIC 负责跟踪。另一支以 RGB-D 目标位置、URDF 可达空间及裕量确定接近位置/朝向/骨盆高度；GVHMR 从视频恢复世界坐标人体姿态（SOMA），与动捕库并用获得关键姿态，ARDY 生成候选，GMR 重定向，臂 IK 修正末端而保持腰腿/根参考，限位与终端静止重定时后交 SONIC。换 arm IK 时腰腿仍由 tracker 控制。全身 Harness RSI 固定模型，区分参考生成误差和执行跟踪偏差。论文未给统一运行频率或最坏延迟保证。

## 源码运行时序图

不适用：官方 [Thinker-RSI](https://github.com/UBTECH-Robot/Thinker-RSI) 预留仓固定版本仅 README，未发布实际入口/训练/验收代码；上图是论文方法流程而非已核实的源码调用序列。

## 实验与评测（v4）

| 仿真场景 | 试验与结果 | 口径 |
|---|---|---|
| RoboDojo 表1，10任务×10回合 | 单 VLA 25/100；S2直控13/100；S2评审VLA 29/100；加 RGB 33/100；加 RGB-D 45/100 | 这组不是双环 RSI 的90% |
| RoboDojo 表2，叠碗、倒球各10回合 | RGB-D 12/20；再加 Harness RSI 16/20；再加 Policy RSI 18/20 | 数据采集、checkpoint验证、最终测试布局不重叠；最后两项各9/10；成功回合 S2 1.40→0.58M token、27.42→21.00 calls，按表值约减58.6%、23.4%，不是所有试次成本 |
| RoboColiseum 表3/4，5任务×10布局 | VLA评审7/50→RGB未来预测16/50；过程得分28.0→44.13%；重试后保留较高分48.53%，仍16/50 | 仅挑高分重试，不能单独归因 Harness RSI；完整桌面清理和爆米花舀取均0/10 |
| DexJoCo 表5/6，6任务×10回合 | VLA评审33/60，加 RGB 39/60；已知21败例重试7/21（HMR），13/21（加 Drift-Aware Review） | 仿真推理暂停；两种评审均可选执行长度；成功任务宏平均 token 0.86→2.15M、23.2→30.9 calls。已知失败上派生检查，不是新任务泛化 |
| Walker C1 SONIC–MuJoCo 表7 | 生成加臂IK精修腕部参考误差34.79→0.01 cm、实测执行误差36.33→3.41 cm、旋转49.12→15.82° | 六目标条件，每条件5个配对初始扰动；每法只6条独立参考。全身IK baseline 实测腕部位置2.11cm、旋转11.03°、yaw0.80°更低；精修法骨盆下降1.84 vs7.71cm、3秒hold漂移0.22 vs0.30cm更低。参考误差不等于执行误差 |
| SIMPLE 表8 | Thinker-RSI WBC 三任务10/10、6/10、6/10，显示均值73.3% | 已发表其他基线是按百分比向上取整转换 k/10，不代表实际十次试验；不与5次开发试验混用 |

真机证据单列：

| 场景 | 结果 | 条件与局限 |
|---|---|---|
| Walker C1 表9，四个累积任务 | 桌面抓放9/10；加转身接近9/10；加下蹲提篮起身7/10；完整搬篮返回工作台扫拢2/10 | 各配置10回合，固定时间/重试预算，定位与抓持误差跨阶段累积 |
| Walker C1 表11，混合控制三项 | VLA 3/50→S2协调22/50（44%）；T1 3/20→12/20，T2 0/20→7/20，T3 0/10→3/10 | 22次成功中12次首试、10次回合内恢复；失败后由操作者重置，非无人连续学习 |
| Walker C1 表12，首末开发迭代 | token T1 100k→20k、T2 400k→90k、T3 1M→130k；时间30→5、50→9、85→20分钟 | 开发迭代变化，不是冻结策略同条件机器平均速度；失败约50%下肢不稳、20%策略运行过长、15% agent 引导碰撞 |
| Cruzr S2 表14，轮式双臂工件入治具 | 17/20（85%）；首末开发迭代≈10M→0.40M token、355→60 calls、60→7分钟（作者约96%、83%、88%降幅） | 初始双手已持工件；主要失败为导航到入治具的残余位姿误差；不是 Walker C1，更不是全任务在线训练 |

## 与其他工作对比

- 对照消融需分别冻结记忆、checkpoint 和评审机制，并保留版本、失败轨迹与留出布局；RoboDojo 两任务双环逐步增益并不单独隔离 VLA 与 WAM 各自的贡献。
- 论文将真实数据用于策略更新的条件明定，但真机主要报告 S2 协调和开发迭代效果，不把仿真的权重更新成绩迁到真机。
- 关注改进器在相同起始策略、任务、预算下能否反复产出更大下一轮收益，才进一步检验递归本身。

## 工程实践

复现先选单一明确子任务，固定 S0 执行器、动作接口和物理完成标准；留出不同布局用于版本接受，记录实测状态、动作前缀、失败/修复和每轮独立评测。对双臂交接/释放等接触动作按持续物理结果判定，建立独立验收，不能让预测或 S2 自述代替真值。硬件运行需单独验证本体状态、足底支撑、碰撞、急停、通信时延和漂移；论文不提供可直接部署的控制代码。

## 局限与风险

作者报告，未独立重跑仿真、真机或模型训练；独立 Thinker-RSI 仓只有 README。官方项目页的 DexJoCo 表号/10.3→48.1分钟描述与 v4 的同候选/执行长度评审协议不一致，项目页仅作方法与展示佐证，量化记录以 v4 PDF 为准。长期迁移、机器人自主生成新技能、全身大模型仍待验证。候选预测、参考精度和局部恢复都不等于真实接触可靠性。

## 结论

这是可审查的双环执行经验积累框架；当前最强直接证据是两项仿真任务的布局留出增益、有限真机混合控制与回合内恢复，不是已证实的开放式递归自改进。

## 关联页面

- [递归自我改进](../concepts/recursive-self-improvement.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [机器人操作](../tasks/manipulation.md)
- [Thinker-WM](./paper-thinker-wm-unified-world-model.md)：A2V 预测技能相关工作，不等于 Thinker-RSI 完整框架发布。

## 参考来源

- [论文一手资料归档](../../sources/papers/thinker-rsi-arxiv-2612-18668.md)
- [官方项目页核验](../../sources/sites/thinker-rsi.md)
- [官方预留仓核验](../../sources/repos/thinker-rsi.md)

## 推荐继续阅读

- [v4 论文 PDF](https://arxiv.org/pdf/2612.18668v4) · [官方项目页](https://thinkercosmos.ubtrobot.com/thinker-rsi/)

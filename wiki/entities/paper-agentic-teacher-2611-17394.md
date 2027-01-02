---
type: entity
project_id: paper-agentic-teacher-2611-17394
tags: [paper,vla,robot-data,imitation-learning]
status: complete
updated: 2027-01-02
arxiv: "2611.17394"
project: https://agentic-teacher-2026.github.io/
original:
  - ../../sources/papers/agentic-teacher-2611-17394.md
sources:
  - ../../sources/papers/agentic-teacher-2611-17394.md
related:
  - ../methods/imitation-learning.md
  - ../methods/generative-data-augmentation.md
  - ./paper-pear-robot-use-rl.md
  - ./paper-touchtwin-2611-17619.md
  - ./xhand-1-pro-u.md
summary: "从基础 VLA 的失败轨迹出发，使用编码智能体构建纠错控制器，再筛选可供基础策略学习的补救演示以进行后训练。"
authors:
  - "Gongyue Teng"
  - "Yuqing Xie"
  - "Yixian Zhang"
  - "Feng Gao"
  - "Shu'ang Yu"
  - "Wenhao Tang"
  - "Jiaji Rao"
  - "Sukai Wang"
  - "Guanghui Ren"
  - "Ya Zhang"
  - "Maoqing Yao"
  - "Yu Wang"
  - "Chao Yu"
  - "Xinlei Chen"
---

# Agentic-Teacher: An Agentic Data Engine for Failure-Driven VLA Post-Training｜Agentic-Teacher：失败驱动的 VLA 后训练数据引擎

[arXiv v3](https://arxiv.org/abs/2611.17394v3) · [PDF](https://arxiv.org/pdf/2611.17394v3) · [项目主页与演示](https://agentic-teacher-2026.github.io/)

> 署名核对（2027-01-02）：[arXiv:2611.17394v3 作者元数据](https://arxiv.org/abs/2611.17394v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**Agentic-Teacher：失败驱动的 VLA 后训练数据引擎**：从基础 VLA 的失败轨迹出发，使用编码智能体构建纠错控制器，再筛选可供基础策略学习的补救演示以进行后训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| BC | Behavior Cloning | 模仿学习的行为克隆目标 |
| FM | Flow Matching | 动作生成模型的流匹配训练损失 |

## 为什么重要

常规数据扩容往往不针对当前策略的薄弱状态；失败驱动数据引擎把真实失败模式映射为纠错样本，使后训练更聚焦。

## 核心信息

| 项目 | 核查来源 |
|---|---|
| 作者或机构 | 清华大学、Striding AI、上海人工智能实验室、AGIBot（Gongyue Teng、Yuqing Xie 共同一作） |
| 原文 | [v3 全文](https://arxiv.org/pdf/2611.17394v3) |
| 代码状态 | 未核实与本研究/设备对应的可运行代码仓库 |
| 核查版本 | arXiv:2611.17394v3（2026-12-24，8页） |

## 核心原理

1. **失败诊断**：基础 π0 在目标任务执行，VLM 教师（GPT-5.6 Sol high reasoning）读取指令、多视角视频、动作日志，追踪因果失败帧，再选在场景仍可恢复的前一状态 t*。按阶段和原因分簇。
2. **局部闭环代码修复**：继承成功 VLA 前缀，利用 SAM3、GraspNet、PyRoki 和 CaP-X/ASPIRE 技能库写程序；少量代表种子 smoke test，失败就分析并修改，成功则扩大至同类状态；保存已验证的技能与失败日志。
3. **数据加工**：对六维手臂动作实施相关噪声（rho=.85、sigma=.02、平移/旋转clip .09/.06）；真实执行受扰动动作但记录名义目标，夹爪不加噪。保留首尾、夹爪切换及任一平移分量>1mm、旋转分量>5mrad、指位置>0.1mm的帧。冻结基础 VLA 按四个时间bin、每chunk 32 Monte Carlo样本计算流匹配误差（评分H=50、7维动作），删除最高10%轨迹；训练H随基准变化。拼接处及末端截断chunk避免不连续监督。
4. **独立部署**：混入基础成功rollout，按原流匹配目标后训练 VLA；最终无需 VLM 或教师工具。仿真教师仅用相机与本体感知接口，不访问特权物体位姿。
## 流程总览

```mermaid
flowchart LR
  A[原 VLA 失败 rollout]
  B[关键帧定位与失败分簇]
  C[编码智能体探索闭环纠错程序]
  D[成功续接轨迹]
  E[动作处理与流匹配损失筛选]
  F[后训练 VLA]
  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```

上述流程图是基于原始资料整理的方法主干，不代表已复现作者模型。

## 源码运行时序图

**不适用：** 在本次核对的一手论文中未确认可运行的官方实现仓库及训练命令，不能把方法图改写为源码运行时序。

## 工程实践

1. 记录失败轨迹、关键状态和类别，验证纠错程序是否真的从失败状态完成任务。
2. 保留时间相关动作扰动与数据质量过滤；逐项比较去空帧和 flow-matching 过滤的贡献。
3. 固定基础 VLA、训练预算与测试任务，另记教师探索花费及可获得的纠错轨迹数量。

## 实验与评测

v3 表II 按各任务等权、后训练每任务50次 held-out 闭环rollout；LIBERO、MetaWorld 的基础初始rollout各500，保持数据总数和微调超参一致；RoboCasa初始每任务150次、全失败。

| 仿真基准 | 基础 π0 | RFT | 全程代码策略 | Agentic-Teacher |
|---|---:|---:|---:|---:|
| LIBERO-10 | 79.4% | 81.4% | 76.0% | 89.8% |
| MetaWorld-10 | 80.4% | 85.2% | 86.2% | 90.6% |
| RoboCasa（三任务） | 0% | 无成功数据 | 30.0% | 30.0% |

LIBERO 用397+79轨迹、MetaWorld 402+89、RoboCasa 184。修复采集覆盖率 84.5%/100%/45.3%、耗时5.95/2.38/14.85h，并非最终模型成功率。

| 真机任务（Franka + Robotiq + 2台D435i） | 基础 | 后训练 |
|---|---:|---:|
| 烤玉米 | 6/20 | 20/20 |
| 桌面整理 | 10/20 | 20/20 |
| 倒水 | 2/20 | 18/20 |

每任务约15条真机纠错轨迹、2000梯度步；阶段监控依赖SAM3和夹爪力反馈，检测失败即停止、手臂回退至介入位姿。三任务合计18/60→58/60（30.0%→96.7%），不代表零样本真机，也非任意故障可复位。倒水成功判定杯口中心≤7mm、倾角>30°。

**消融与成本口径**：仅两项LIBERO任务，120成功程序轨迹训练4000步，原始程序数据0% → 加噪68% → 去静帧84% → 再过滤最高10%损失95%；随机丢10%为79%；不加噪仍0%，说明执行成功不代表示范可学习。两项零成功RoboCasa任务每项400环境尝试内收集139条平均成功轨迹（PPO 0），不是同算力或同Token成本比较。

**版本核对**：arXiv摘要仍写LIBERO +8.4个百分点、旧v1记录87.8%；v3表II逐任务复算79.4→89.8（+10.4个百分点），主页主结果一致；主页two-moka交互卡24→78与表II 24→94不同，采用论文表II为统计依据。全部为作者报告。
## 与其他工作对比

相比 [PEAR](./paper-pear-robot-use-rl.md) 以交互奖励直接进行 RL，Agentic-Teacher 以教师程序产生纠错示范供 VLA 后训练，二者监督信号与部署开销不同。

## 结论

**从基础 VLA 的失败轨迹出发，使用编码智能体构建纠错控制器，再筛选可供基础策略学习的补救演示以进行后训练。**

1. 先根据失败原因确定需要新增哪些样本，而不是盲目扩充全部训练集。
2. 程序控制器完成任务不代表原 VLA 能模仿成功，过滤与扰动处理不可略过。
3. 分开统计训练时生成数据成本与推理时最终 VLA 开销。

## 局限与风险

纠错依赖感知/运动工具覆盖、场景可恢复性和冻结策略筛选器；复杂接触、柔体、指内重定向欠缺通用技能，溢出液体/倾倒物不能靠回退手臂恢复。高成功任务也可能因多任务微调下降（book-caddy −4pp）。未确认官方可运行源码、权重或数据许可，未独立复现，不能推广至未见本体。

## 关联页面

- [paper pear 2611 18562](./paper-pear-robot-use-rl.md)
- [paper touchtwin 2611 17619](./paper-touchtwin-2611-17619.md)
- [xhand 1 pro u](./xhand-1-pro-u.md)
- [模仿学习](../methods/imitation-learning.md)
- [数据增广](../methods/generative-data-augmentation.md)
- [vla 路线](../../roadmap/depth-vla.md)

## 参考来源

- [一手原文核对记录](../../sources/papers/agentic-teacher-2611-17394.md)

## 推荐继续阅读

- [最新版正文](https://arxiv.org/pdf/2611.17394v3)
- [作者/扩展资料](https://arxiv.org/abs/2611.17394)


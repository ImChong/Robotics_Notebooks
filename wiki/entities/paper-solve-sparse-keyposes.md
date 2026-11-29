---
type: entity
project_id: solve-sparse-ordered-keyposes
arxiv: "2611.34750"
project: https://serenos.github.io/solve-website/
tags: [paper, manipulation, agentic, robotics, tsinghua, nvidia]
status: complete
updated: 2026-11-29
summary: "多模态 LLM 每轮提交一小段有序的绝对末端位姿；稀疏度量深度、运动规划和执行反馈支撑机器人闭环，避免逐步请求模型。"
original:
  - ../../sources/papers/solve_sparse_keyposes_arxiv_2611_34750.md
sources:
  - ../../sources/papers/solve_sparse_keyposes_arxiv_2611_34750.md
  - ../../sources/sites/solve-sparse-keyposes.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-agent-harness.md
  - ../tasks/manipulation.md
  - ./paper-x-harness.md
---

# SOLVE：稀疏有序关键位姿机器人智能体 / SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulator

## 一句话定义

让大模型描述末端需要依次到达的少量绝对位姿，交给规划器补足运动；执行完成或失败后再观察并决定下一段，而不是每个伺服步都调用模型。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| LLM | Large Language Model | 多模态智能体决定观测、补测和下一段关键位姿 |
| 6-DoF | Six Degrees of Freedom | 末端三维位置与方向，另指定夹爪开度 |
| IK | Inverse Kinematics | 将笛卡尔运动目标映射到可执行的关节目标 |
| NCC | Normalized Cross-Correlation | 校准多视图中沿极线寻找匹配，用于稀疏度量查询 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 清华大学（Tsinghua University）电子工程系、英伟达（NVIDIA） |
| 资料 | [arXiv:2611.34750v1](https://arxiv.org/abs/2611.34750)，2026-11-25；[作者项目页](https://serenos.github.io/solve-website/) |
| 平台 | RoboDojo-Sim 双 ARX-X5、RoboLab-120 Franka、真机 UR12e 配腕部双目和固定第三视角 |

## 为什么重要

在自由空间，模型通常不需要逐帧告诉机械臂怎样走；而在遮挡、抓取或接触位置不准时，一个固定的开环程序也很难纠错。论文用稀疏有序的动作接口折中：保持执行层连续控制，减少语言模型等待，并在一段动作之后重新观测。对 57,534 条成功 DROID 遥操作的压缩分析说明抓取或释放区段往往可以近似成少量关键节点，而不是用这些轨迹训练策略。

## 核心原理

1. **查询少量空间点。** 由模型选择与下一段操作有关的像素，通过多视图极线匹配和三角化估计世界坐标，匹配失败用单目深度后备；真机可读腕部双目。结果附测量来源，模型可重测而不必接受每个结果。
2. **输出绝对、有序的关键位姿。** 单次移动调用通常最多 5 个位姿，真机绘画放宽到 30 个。未指定的位置、方向或开度维度保持不变，按段规划并在到达后才改变夹爪；无法规划或出现滑移时把失败点和新观测带回模型。
3. **经验保存为文本，不改模型。** 对模拟难题，从与评测不同的布局收集试跑反思，合并为有限条规则，测试前冻结。真机不使用任务经验笔记或指南；某些模仿任务仍会在上下文中展示一次人类动作。

```mermaid
flowchart TD
  O["任务、相机图像、机械臂状态与上轮结果"] --> A["多模态 LLM 选择一个工具"]
  A -->|空间不确定| Q["查询相关像素的世界坐标与测量来源"]
  Q --> A
  A -->|执行| K["提交少量绝对末端关键位姿"]
  K --> P["分段规划与执行，到位后操作夹爪"]
  P --> F["采集新观测和执行或失败反馈"]
  F --> O
```

## 工程实践与评测

| 环境 | 作者报告 | 读数边界 |
|---|---:|---|
| RoboDojo-Sim | 74.5% | 官方 seed 3，42 个任务 × 50 回合；指南与离线经验依协议使用，Open 无指南 |
| RoboLab-120 | 79.8% → 84.5% | 120 个任务各 5 回合；仅加入不同布局写成的经验笔记，不是模型训练 |
| UR12e 真机 | 75/85，约 88%；平均 6.6 分钟/回合 | 自设 16 个任务，无预采训练示范；不等于高速操作或工业节拍 |
| RoboDojo 逐步比较 | 约 $1.7 对 $21.1 / 回合 | 作者按 API token 与缓存价核算；不是完整部署成本 |

评估动作接口时，可把「每次请求几个关键位姿」与任务成功、错误恢复次数、模型等待、执行时间分开记录。论文表 5 的消融从 22.9%（逐步）到 49.5%（加入关键位姿）、62.2%（加入点查询）及 68.3%（加入笔记），它与官方榜的任务平均与种子不同，不宜相减。

## 与其他工作对比

- [X-Harness](./paper-x-harness.md) 比较代码、运动原语及冻结 VLA/WAM 的职责分配，可把常规测试压到零 VLM 调用。SOLVE 保留决策模型在每段之后的闭环，依赖度量观测与运动规划，不需训练好的 VLA 执行每段；长程效率用不同口径评测。
- [Show-Harness](./paper-show-harness.md) 同样通过工具给视觉语言模型提供机器人执行接口；SOLVE 的重点是一次移动调用容纳**多关键位姿**，并在几何查询与执行器之间显式回传结果。不能把同类接口视作等同的评测协议。

## 局限与风险

- 段间反馈不能替代段内连续力控；插入等接触操作仍受深度误差、运动学与推理等待影响。论文未验证接触敏感任务中的无限制通用执行。
- 测试结果依赖相机和机器人的匹配配置、模型及提示；模拟中使用经验并不等同于完全无准备。
- **源码运行时序图：不适用。** 截至 2026-11-29，作者项目页代码按钮仍是占位；本文流程图根据论文，未复验公开运行实现。

## 结论

稀疏关键位姿适合作为高层规划与连续执行之间的接口，尤其是大段自由空间运动与局部精细操作交替的任务。

- 先把时序相邻的多个末端目标打包，再按环境反馈推进。
- 对关键接触点记录深度来源，不能把单目回退当精确标签。
- 段间视觉、段内伺服及接触保护应分别验证；不能用成功率代替节拍或安全评估。

## 关联页面

- [智能体机器人操作策略](../methods/agentic-manipulation-policies.md) · [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [机器人操作任务](../tasks/manipulation.md) · [具身智能体评测](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [论文全文归档](../../sources/papers/solve_sparse_keyposes_arxiv_2611_34750.md)
- [作者项目页与演示归档](../../sources/sites/solve-sparse-keyposes.md)

## 推荐继续阅读

- [论文 §3–4 与附录 B：位姿接口、工具及评测协议](https://arxiv.org/html/2611.34750v1)
- [作者演示与不同任务实际耗时](https://serenos.github.io/solve-website/#demos)

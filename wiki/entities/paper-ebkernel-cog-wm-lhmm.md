---
type: entity
project_id: ebkernel-cog-wm-lhmm
arxiv: "2612.04008"
project: "https://www.ebkernel.com/research/cog-wm-1.5/"
tags: [paper, loco-manipulation, agent, memory, wam, ebkernel, northeastern-us, ucas, cmu, tsinghua]
status: complete
updated: 2026-12-25
summary: "Cog-WM LHMM 将固定 XR1、显式记忆、工具和规划 Agent 连接；历史增强观测 Harness 65.0→70.6%，独立 Future-all 预测监督效果随数据规模变化；可部署接口配置在 RoboCasa 仿真榜单65.2%，不是真机实验。"
original:
  - ../../sources/papers/ebkernel_cog_wm_lhmm_arxiv_2612_04008.md
sources:
  - ../../sources/papers/ebkernel_cog_wm_lhmm_arxiv_2612_04008.md
  - ../../sources/sites/ebkernel-cog-wm-1-5.md
  - ../../sources/sites/ebkernel-cog-wm-lhmm-leaderboard.md
related:
  - ../methods/robot-agent-harness.md
  - ../tasks/loco-manipulation.md
  - ../methods/agentic-manipulation-policies.md
  - ./ebkernel-cog-wm.md
---

# Cog-WM LHMM（Cog-WM 1.5 与 Bi-Agent）：显式记忆和预测监督的长程移动操作

## 一句话定义

将固定 XR1 技能执行器与规划 Agent、观察及直接运动工具组合，显式区分历史经验、已观测事实和暂定假设；Future-all 是独立的预测监督实验。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| LHMM | Long-Horizon Mobile Manipulation | 长程移动操作 |
| XR1 | Xiaomi-Robotics-1 | 底层动作执行模型 |
| SFT | Supervised Fine-Tuning | 监督微调 |
| RSI | Recursive Self-Improvement | 开发期提示词迭代 |
| KV | Key Value | 动作专家读取主干中间缓存 |

## 为什么重要

历史成功经验无法证明当前物体仍在那里或抓取仍成立；Agent 应分开已观察条件和推测、明确重新检查时机。LHMM 将历史结果、新模块实现和未来工作分开。

| 条目 | 内容 |
| --- | --- |
| 机构 | 具脑磐石（EBKernel Technologies）、美国东北大学（Northeastern University）、中国科学院大学（UCAS）、卡内基梅隆大学（CMU）、清华大学（Tsinghua） |
| 论文 | [arXiv v1](https://arxiv.org/abs/2612.04008v1)，2026-12-02 |
| 证据 | 两组仿真研究与另一个公开仿真榜单提交 |
| 开源状态 | 榜单明确 Open Source: no；完整工程、权重与记录未取得 |

## 核心原理

```mermaid
flowchart TD
 A["任务文本 + 当前观测"] --> B["Planner"]
 C["冻结历史经验（按任务）"] --> D["预算化读取"]
 D --> B
 E["环境谓词、近期事件、暂定 notes"] --> B
 B --> F{"选择工具"}
 F --> G["XR1 固定技能"]
 F --> H["观测 / 几何 / 直接运动"]
 G --> I["Harness + 仿真执行"]
 H --> I
 I --> J["新观测与反馈"]
 J --> E
 J --> B
 K["训练 RGB 历史 + 未来帧"] --> L["Future-all 辅助监督"]
 L --> M["独立 XR1 SFT 实验"]
```

### 显式记忆证据边界

冻结经验 Fτ 是按任务的文本资源、配方和历史评估（43任务111文件，来源 RPent-memory revision 551fc315...），不自动重放。当前工作状态 E=(P,R,N)：环境反馈替换 P（缺失为 unknown），R保留近期6事件；N为 hypothesis/geometry/plan，最多8条每条600字符、四工具边界后过期，geometry 在物理运动后失效。页读最多4000字符，总24000字符，每次查询最多5命中，按词项重叠+0.5策略资源优先排序；非学习式/跨任务检索。哈希检查并非判断真确。

当前实现 none/frozen/working/hybrid 四模式；存在资源且开启时，物理动作前读取非空资源页。历史70.60%使用旧的 full-task read，没有分页、working-state注入或跨 episode 写回。RSI指定34任务×5seed=170开发 cells，两轮候选，更多成功且错误不增才接纳，另850 final cells/提示；无该方案最终收益结果。

### XR1 执行器与 Future-all

归档 Human300 训练（300任务、32,043轨迹、29,106,226帧、20Hz）。三RGB视图 left/right/wrist×4帧（t−6,t−4,t−2,t），四14维state padding 4×60，输出16×12动作 padding 16×60。state 0–5 EEF位置/旋转向量、6–7双夹爪关节、8–13底座位姿。

| 动作 index | 含义 |
| --- | --- |
| 0–2 | 基座系末端平移归一化增量 |
| 3–5 | 末端旋转归一化增量 |
| 6 | 夹爪，≥0.5关 |
| 7–9 | 底座 x/y/yaw 速度输入 |
| 10 | 躯干位置控制输入 |
| 11 | hybrid 模式，≥0.5底座 |

Future-all 在已有视觉 token 上预测 t+20帧（1s）；3视图×2时间组×64=384 token，宽2560；两层 GELU 预测头中间宽度未知，冻结视觉 teacher 对齐视图/空间位置，0.1 MSE/d+0.9 cosine loss，辅助权重从434更新后爬升至2000时0.02。执行时无新增query和teacher/预测头/未来帧。官方报告图6的稀疏事件查询、自适应跨层 KV 融合不是论文 v1 测量的 Future-all。

## Harness 评测与配置对比

| 独立配置 | SR | 条件 |
| --- | ---: | --- |
| 公开适配 XR1 参考 | 58.20% | 历史归档 target50 |
| XR1 一轮 SFT | 65.00% | 历史归档 |
| XR1 120k updates | 62.88% | 优化器/分布式配置亦变 |
| 旧完整 Harness | 70.60% | 特权几何、在线任务进度、直接工具、同任务经验 |
| 榜单 Cog-WM LHMM | 65.2% | 另一配置，排除在线任务进度、物体 GT 坐标 |

2,500历史配对格子312救回、172退化，差140/2500=+5.60pp，任务聚类 bootstrap 95%区间[3.28,8.08]pp，不消除额外观察和计算混淆。first-attempt 1755/2500=70.20%，额外26次尝试不能全叫基础设施异常。旧归档908,484,144输入tokens（缓存849,467,264是子集）、planner loop 480,958.6s为并行 episode累计，单次中位152.75s，不是GPU推理或 campaign总耗时。

## Future-all 的同数据评测对比

| Future-all（独立 policy-only） | SFT | Future-all |
| --- | ---: | ---: |
| 5K demos / pretrain | 50.40% | 51.52% |
| 5K demos / target | 46.68% | 51.00% |
| Human300 / pretrain | 63.72% | 63.92% |
| Human300 / target | 59.96% | 58.92% |

Future-all 原始实现及完整 checkpoint/seed manifest 缺失，不能将增益与65→70.6%叠加。

## 工程实践

历史XR1一轮56,849 updates 用48 A800/约30.97h，推理八L20副本和16步动作块，不是在线推理Hz。

## 源码运行时序图

**LHMM 自身不适用**：论文 Appendix D 记录 Harness revision 3344208a... 与 memory_eval.py、MCP bridge/SSH/HTTP 路由，未获得可以运行的公开源码。上图是论文信息流，非源码追踪。

以下仅为论文引用的 **上游 XR1 官方 evaluator**（固定 revision 0dd7aef8...）及 RoboCasa adapter（e1e53558...）代码调用关系；这些代码公开不意味着 Cog-WM LHMM 本身开源。

```mermaid
sequenceDiagram
 participant E as XR1 eval entry
 participant R as RoboCasa 环境
 participant C as EvalClient
 participant S as 原生模型服务
 E->>R: reset(seed), 收集14D状态和3路图像
 loop 物理步
  opt 动作队列空
   E->>C: infer(4帧历史, instruction)
   C->>C: padding 60, processor
   C->>S: Client TCP request
   S-->>C: actions
   C-->>E: decode_action + 12D切片
  end
  E->>R: step(convert_action)
  R-->>E: 新观测和终止计分
 end
```

四个固定版本上游文件语法编译通过；CPU 合成数据测试14D状态构建、四帧stride2与12D动作划分三项通过，未加载模型/运行仿真。原始路径及匹配范围见[源归档](../../sources/papers/ebkernel_cog_wm_lhmm_arxiv_2612_04008.md)。

## 局限与风险

70.60%使用 simulator native progress/success、geometry/contact 等额外观察与工具，不符合官方 agentic 过程观测要求。另一个榜单提交 #41（11-04，12-24更新总榜第4）65.2% =1629/2500，保留原生 depth 和 terminal-only feedback，仍为模拟器结果；报告称 Real 版本可用于实际世界，但没有该配置真机成功率。Composite-Unseen 不等于无同任务历史经验；新版记忆/RSI 的单独效应未测；神经机制是功能类比，非生理同构。

## 结论

- 冻结checkpoint、任务矩阵、工具与观测，再做四模式记忆消融。
- 历史建议不是真实观察，保留unknown并在运动后重新定位。
- 报告首尝试成功、选中有效成功、重试耗时与感知来源。
- Future-all 小样本增益不能外推到大量数据或整个系统。

## 关联页面

- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [长程移动操作](../tasks/loco-manipulation.md)
- [具身 Agent 操作策略](../methods/agentic-manipulation-policies.md)
- [Cog-WM 路线](ebkernel-cog-wm.md)
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 推荐继续阅读

- [LHMM 原文](https://arxiv.org/pdf/2612.04008v1)
- [RoboCasa365 榜单](https://robocasa.ai/leaderboard.html)
- [原始提交详情](https://github.com/robocasa-benchmark/leaderboard/blob/main/submissions_md/Cog-WM-LHMM_2026_11_04.md)

## 参考来源

- [论文原文归档](../../sources/papers/ebkernel_cog_wm_lhmm_arxiv_2612_04008.md)
- [官方1.5报告](../../sources/sites/ebkernel-cog-wm-1-5.md)
- [原始榜单提交](../../sources/sites/ebkernel-cog-wm-lhmm-leaderboard.md)

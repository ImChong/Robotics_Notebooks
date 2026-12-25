---
type: entity
project_id: openxnav
arxiv: "2612.39195"
project: https://zyt-aim.github.io/OpenXNav/
code: https://github.com/ZYT-AIM/OpenXNav
tags: [paper, sjtu, zhuoyu-technology, navigation, vln, agent, legged, asynchronous, spatial-memory]
status: complete
updated: 2026-12-25
summary: "OpenXNav 让基础模型用全景历史与位姿、地图工具和像素目标驱动异步几何规划，在16次野外试验累计5.270km无人工运动接管，但3次含物理交互帮助；官方仓仅预告代码。"
original:
  - ../../sources/papers/openxnav-arxiv-2612-39195.md
  - ../../sources/sites/openxnav.md
sources:
  - ../../sources/papers/openxnav-arxiv-2612-39195.md
  - ../../sources/sites/openxnav.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../tasks/vision-language-navigation.md
  - ../methods/robot-agent-harness.md
  - ./paper-supernav-1-5.md
  - ./paper-supernav-agentic-navigation.md
  - ./paper-lightnav-0.md
---

# OpenXNav：面向开放世界导航的通才物理智能体

## 一句话定义

OpenXNav 不预设任务类别或显式语言子任务分解，使用带位姿的全景视觉历史、数字地图和共享物理工具，让基础模型决定去哪里，再由异步低层几何规划求出怎么走。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLN | Vision-and-Language Navigation | 视觉语言导航 |
| POI | Point of Interest | 数字地图兴趣点 |
| LIO | LiDAR-Inertial Odometry | 激光惯性里程计 |
| SPL | Success weighted by Path Length | 成功率按路径长度加权 |
| BEV | Bird's-Eye View | 鸟瞰自中心空间表示 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 机构 | 上海交通大学（SJTU）、卓驭科技（Zhuoyu Technology） |
| 作者 | Han Zheng、Zhe Chen、Yijian Li、Guli Zhang、Kaixuan Wang、Xiaozhi Chen、Shaojie Shen、Ming Yang、Tong Qin |
| 论文 | arXiv v1 2026-12-23 |
| 真机 | 轮足四足，Insta360 X5，Livox Mid-360，Jetson Orin NX |
| 软件 | 低层 SCAN-Planner + Elevator-LIO，模型通过 Codex 使用 GPT-6.1 Terra、GPT-6.2 sol、GPT-6.3 Astra（论文披露，非自有开源模型） |
| 发布 | 官方 GitHub 仅 README 与图片，代码待发布，无有效许可证/权重/评测日志 |

## 为什么重要

开放世界的难点不是所有目标都已给定，而是机器人经常需要自主获得信息。比如用户只告诉机器人几个建筑编号，系统可主动寻找路牌并调整观察位置，再继续导航；同样的 Move 也可用于探索、回访和进入目的地。

## 核心原理

1. **多模态上下文：** 四个90°透视视图（0前、1右、2后、3左），每帧与同一采集时刻的位置（m）、朝向（rad）绑定。原始用户请求、参考图片、过去交互/工具结果及最新观察送入模型；不预建语义拓扑地图，但低层仍用连续定位和占据地图。
2. **工具接口：** 数字POI查询和地图查询给出候选地点/步行路线；物理工具 Move(i,u,v)、Wait、Stop。u,v∈[0,1] 从左上角计，目标只能选择当前一组视图中的可行走地面。模型不直接输出米制位移或腿部电机指令。
3. **像素反投影：** 齐次像素 q=((W−1)u,(H−1)v,1)，用采集时刻相机外参将 K⁻¹q 转成里程计坐标射线，穿过 LiDAR 生成的占据地图找固定3D目标；SCAN-Planner 从最新机器人位姿生成局部可行轨迹，随新几何更新。
4. **两层异步：** 一次模型响应以 request ID 绑定源帧及源位姿，等待期间保持上一活动目标；不是把过时像素直接投影到最新机身坐标。历时较长的上下文压缩后台只替换快照，之后累积的原始互动按时间追加，不覆盖更新。

## 流程总览

```mermaid
flowchart LR
  U["原始任务与参考图"] --> V["基础模型推理"]
  C["4视图与采集时刻位姿"] --> H["历史和最新交互"]
  H --> V
  V --> M["POI及地图工具"]
  M --> H
  V --> P["当前源帧的像素目标"]
  P --> G["LiDAR占据射线求交"]
  G --> S["SCAN-Planner 从当前位姿规划"]
  S --> E["底层执行与反馈"]
  E --> C
  H --> B["后台压缩快照"]
  B --> H
  V --> W["Wait 或 Stop"]
```

## 部署输入输出

| 组件 | 输入 | 输出 |
|---|---|---|
| 慢推理 | 当前与历史全景、采集位姿、原始语言/参考图、历史行动与地图工具结果 | Move(view index, normalized u,v)、Wait/Stop、数字地图查询 |
| 几何转换 | 源帧内参/外参及占据地图、像素 | 固定里程计坐标3D目标 |
| 快规划/执行 | 当前里程计位姿、目标、局部几何 | 可更新的局部轨迹及机器人运动 |

论文报告真实模型推理通常2–5s；并未报告运动控制器、规划器或电机环准确频率。不能以等待中位数0推断模型实时毫秒推理。

## 评测与指标

| 实验 | 条件 | 结果（作者报告） |
|---|---|---|
| 真机野外 | 十种环境，16次，累计5.270km | 无人工运动接管；3次有人协助非导航交互 |
| 单次送餐 | 1条初始指令，往返室内外与跨楼层 | 1.723km，需人开门禁、装餐；不能自行操作物体 |
| Habitat-GS（38配对五目标） | 全历史 | SR5 89.5%、SPL 54.3 |
| 同上 | 去历史图像 | 73.7%、39.7 |
| 同上 | 滑动窗口5次互动 | 71.1%、29.6 |
| 同上 | 去当前/历史位姿 | 86.8%、54.1 |
| OpenNav-100 | 像素/BEV/离散动作 | SR 91/77/59%；SPL 77.69/67.40/53.23 |
| 同路线串行 vs 异步 | 相同模型、控制器和历史 | 平均42.88→32.27s；等待中位5.92→0s，异步3条短等待 |
| 350轮上下文增长 | 不压缩 vs 异步压缩6次 | 峰185,167→33,924 tokens；末25轮不压缩6.01s，压缩各25轮段均2.16–3.30s |

另150个2–5目标长程回合，初目标到达97.3%，后续按可用回合数分别150/112/75/38计算，133/150全部访问并Stop。不要混合有不同任务长度的分母。论文没有公开 paired discordance 或逐回合数据，不能仅由34/38与28/38复算显著性。

## 对比与结论

- 相较 [SuperNav](paper-supernav-agentic-navigation.md) 和 [SuperNav-1.5](paper-supernav-1-5.md)，作者强调保留多模态原始观察而非预先选择语义图信息；比较采用他人报告，结果不证明所有有结构记忆的系统都更差。
- [LightNav-0](paper-lightnav-0.md) 原指令59%/55.72，串接 OpenXNav 语言子任务后57%/50.18；这个未联合训练的串接对照说明接口重复语义 grounding 的风险，不足以否定整个层级分解范式。
- 关键创新是基于源时刻几何锚定把高层语义和快规划解耦，适合低频云端决策与高频局部执行；后台摘要避免长历史挤满上下文。
- 无额外训练不等于无依赖：使用商用基础模型和数字地图工具、激光定位与规划。公开图示不是可运行控制实现。

## 工程实践

对于开放世界导航，先验证源帧 timestamp、相机光学/里程计坐标及请求 ID 的一致性，再实现局部规划边界、停止规则、失效数据拒绝及受控指标；真实人机环境须单独做安全评估。论文未提供该软件的完整源代码，勿把上游规划器仓误作整体项目。

## 源码运行时序图

**不适用（整体代码待发布）**：官方仓固定提交仅README与媒体，没有 OpenXNav harness、执行/训练脚本、权重及实际 API 调用。上面流程按论文 §4，并非源码调用链。上游 SCAN-Planner 与 Elevator-LIO 公开仓见来源，但未验证整体集成。

## 局限与风险

- 真机16次记录不是独立随机抽样场景上的无条件泛化成功率；有3次人为操作援助，无法自动拿餐、按电梯按钮。
- 论文小尺度仿真中去位置影响小，不代表停车场、长走廊等重复环境无须定位。
- 历史压缩可能遗漏后来有用的视觉信息；未见公开的失败恢复和长程原始日志。
- 官方源码与评测原始数据未发布，当前无法按论文完整复现；性能为作者报告。

## 关联页面

- [机器人导航工程流程](../methods/robot-navigation-workflow.md)
- [视觉语言导航](../tasks/vision-language-navigation.md)
- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [SuperNav-1.5](paper-supernav-1-5.md)
- [SuperNav](paper-supernav-agentic-navigation.md)
- [LightNav-0](paper-lightnav-0.md)
- [导航纵深路线](../../roadmap/depth-navigation.md)

## 参考来源

- [完整 arXiv 论文核读](../../sources/papers/openxnav-arxiv-2612-39195.md)
- [官网与源码预告仓核查](../../sources/sites/openxnav.md)

## 推荐继续阅读

- [原文](https://arxiv.org/abs/2612.39195)
- [项目主页](https://zyt-aim.github.io/OpenXNav/)

---
type: entity
project_id: navbrain-vln
tags: [paper, vln, navigation, reinforcement-learning, multimodal]
status: complete
updated: 2026-12-10
venue: "XYZ Embodied AI technical report, 2026"
project: "https://xyz-eai.com/news/news-72.html"
summary: "NavBrain-VLN 用执行反馈重标难例、按物理路线分歧加权 RL，并让专用导航策略在仿真中向冻结的通用 VLM 请求有限纠错。"
original: ../../sources/papers/navbrain_vln_xyz_technical_report_2026.md
sources:
  - ../../sources/papers/navbrain_vln_xyz_technical_report_2026.md
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/robot-navigation-workflow.md
  - ./paper-lightnav-0.md
---

# NavBrain-VLN：自演化训练与按需协同的视觉语言导航 / A Self-Evolving Learning and Collaborative System for Vision-Language Navigation

## 一句话定义

NavBrain-VLN 先用导航策略真实走过的仿真轨迹重新定位错误，再把额外的通用视觉语言推理留给需要求助的决策。真机评测跑的是无外援的独立策略。

## 英文缩写速查

| 缩写 | 英文全称 | 作用 |
|---|---|---|
| VLN | Vision-Language Navigation | 根据视觉与指令在环境中导航 |
| SFT | Supervised Fine-Tuning | 用示范动作与辅助标注微调策略 |
| DER | Dynamic Experience Refocusing | 官网对训练中动态调整学习重点的称呼 |
| VLM | Vision-Language Model | 默认由专用策略导航，通用模型按需核验 |
| SR / SPL | Success Rate / Success weighted by Path Length | 成功率与含路径效率的成功指标 |

## 为什么重要

图像上预测出许多散开的点，并不一定意味着路线难选：这些点可能都在同一条可通行走廊。报告用物理路线而不是像素分散度定位真正的分岔，并把决策和投影、规划、碰撞处理等控制层职责分开。

## 核心原理

1. **建立决策级样本。** 训练语料包含 970,209 条指令条件决策，覆盖 861 个室内仿真场景、61,029 条指令。策略从全景或单前视、历史观测和指令预测像素目标或 STOP；初始难度标注和求助标签作为训练信号。
2. **训练时动态纠错。** 从 Qwen3.5-9B 起步做监督微调，再把当前策略在仿真中走偏、循环或错误停止的执行片段定位到决策级，核验后重采样或重标。最后将候选像素用深度投影到可行路线上，综合路线分歧和质量差异做在线 RL 加权。部署时不再更新模型参数。
3. **推理时有限交接。** 正常执行专用策略目标；若策略输出 CALL，冻结的通用 VLM 收到当前观察、历史、缓存提案与执行反馈。KEEP 继续原提案，INTERVENE 替换目标。每次最多接管 1–3 个高层决策（不是底层运动步数），然后回到专用策略；检查观察 ID、视图、像素边界和接管长度。

```mermaid
flowchart TD
  A["离线决策样本与初始难度"] --> B["监督微调"]
  B --> C["仿真执行并定位错误"]
  C --> D["修正标签与路线感知强化学习"]
  D --> E["部署固定导航策略"]
  E --> F{"策略是否请求协助？"}
  F -->|否| G["执行或停止"]
  F -->|是，仅仿真已验证| H["通用 VLM 核验缓存提案"]
  H -->|KEEP| G
  H -->|INTERVENE| I["最多三个高层决策后交还"]
  I --> E
  G -->|继续导航| E
```

## 工程实践

实现时把视觉语言策略输出与控制接口分开：校验像素目标及深度、重建三维航点，再由独立控制器执行。Habitat 的可通行几何与跟随器不等同于真实机器人的控制器；真机用 AgiBot D1 Edu、ZED2、Livox MID360、Jetson Thor T5000，本地执行单前视策略。可对照[视觉语言导航](../tasks/vision-language-navigation.md)和[机器人导航工作流](../methods/robot-navigation-workflow.md)设置接口检查。

复测时固定传感器、终止距离和控制器，分别记录无调用、随机调用、学习调用三组的成功率、SPL、每回合耗时和失败恢复。对过期观测和失效深度单独记录拒绝率。未核实官方代码、数据或权重的可执行入口，上图是论文级流程，不是源码运行图。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

| 设置 | 作者报告 | 解读 |
|---|---|---|
| R2R-CE，仿真全景 | 独立 79.3% → Astra high 协同 82.5%；每回合均时 65.0→83.0 秒 | 学习触发的 82.5% 高于同模型随机触发的 78.8%；协同不是比独立更快 |
| RxR-CE，仿真全景 | 83.8%→87.7% SR；SPL 75.9%→74.7% | 成功率提高但路径效率指标下降 |
| 固定第二阶段起点、20 个在线周期 | 均匀 76.3%，像素分歧 75.2%，路线熵 77.2%，带质量门控 79.3% | 表 11 的均匀值不同于表 9 全流程对照的 75.8% |
| D1 Edu 真机，固定 6 项英文指令，每项 5 次 | 独立单前视 26/30；同平台 InternVLA-N1-System2 14/30、LightNav-0 5/30 | 无通用 VLM 外援，且只覆盖一个平台和有限任务，不是跨楼宇泛化结果 |

## 结论

有价值的不是让大模型接管导航，而是先让专用策略学会辨认真实路线分歧，再验证外援是否值得调用。现有真机结果验证的是独立导航，不是这套协同机制。

## 局限与风险

- 附录 A 的失败样例中，有的机器人进入过目标判定区域却在不正确的位置停止；路线选择改善不等于到达识别改善。
- 学习触发约占所报告仿真决策的 22%，并非 API 请求的平均次数。协同是否能在真机上承受时延、深度失效和通信故障仍待评估。
- 报告中的场景隔离是作者声明；数据和代码暂未核实公开，未复跑模型或硬件结果。

## 关联页面

- [视觉语言导航（VLN）](../tasks/vision-language-navigation.md)
- [机器人导航工作流](../methods/robot-navigation-workflow.md)
- [LightNav-0](./paper-lightnav-0.md)

## 参考来源

- [星源智技术报告原文与核对记录](../../sources/papers/navbrain_vln_xyz_technical_report_2026.md)
- [官方发布稿](https://xyz-eai.com/news/news-72.html)

## 推荐继续阅读

- [原文 §5–7：训练、部署与协同对照](https://xyz-eai.com/static/file/Navbrain_V3.pdf)
- [LightNav-0.5：另一种程序化环境扩展与导航后训练路线](./lightnav-0-5.md)

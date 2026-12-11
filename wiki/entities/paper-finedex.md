---
type: entity
project_id: finedex
tags: [paper, humanoid, manipulation, dexterous-manipulation, sim2real, berkeley, harvard]
status: complete
updated: 2026-12-10
arxiv: "2611.34884"
project: "https://finedex.github.io/"
summary: "FineDex 用可编辑的手指级人–物交互作为先验，让代理在随机化数字孪生中演练接触程序，再在 G1 灵巧手上执行。"
original: ../../sources/papers/finedex_arxiv_2611_34884.md
sources:
  - ../../sources/papers/finedex_arxiv_2611_34884.md
  - ../../sources/sites/finedex-project.md
related:
  - ../tasks/loco-manipulation.md
  - ../tasks/manipulation.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ./dataset-arctic.md
  - ./paper-embodyhoi.md
---

# FineDex：从细粒度人–物交互生成到人形灵巧操作 / Bridging Fine-Grained Human-Object Interaction Generation to Dexterous Humanoid Manipulation

## 一句话定义

先生成满足指定手、手指和触点意图的人–物运动，再让代理在数字孪生中搜索并验证可由机器人执行的接触程序，而非直接重放人的轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HOI | Human–Object Interaction | 人体、双手和物体状态的联合运动 |
| DDIM | Denoising Diffusion Implicit Models | 用于从条件扩散模型采样动作 |
| FC-SR | Finger-Conditioned Success Rate | 任务完成且指定手指主导持续接触的成功率 |
| FID | Fréchet Inception Distance | 论文用于衡量真实/生成序列特征的分布差异 |

## 为什么重要

物体开到了目标角度，并不代表机器人按要求使用了指定手指。生成轨迹可能符合人的动作意图，却不满足机器人的臂展、关节限位或摩擦接触。FineDex 把意图、运动先验与机器人执行可行性分开验证。

## 核心原理

1. **生成结构化的人–物运动。** 扩散模型综合文本、物体表面点、铰链状态和手指锚点，协同生成身体、手和物体。主/静止手用姿态偏移引导；同初始噪声的两条采样轨迹只在指定手指通道混合，使未指定手指不随之乱动。
2. **把接触意图显式化。** 对指定指腹加贴近约束，同时考虑穿透、非指定手指与手掌的排斥及时间平滑；不把“手指弯曲了”当成“指定手指接触了”。交互网格重定向保留物体坐标系中的手–物关键点关系，并纳入关节限位和非穿透约束。
3. **用数字孪生练习，而非重放。** 多模态代理可从生成触点、几何合成候选或非测试 ARCTIC 抓握库选择接触，按铰链运动段构造腕位、手形、辅助手与执行参数。用域随机仿真结果、触点统计及失败画面修订；让前四个达标候选额外复练，选择最稳的程序执行，不在实机在线重规划。

## 流程总览

```mermaid
flowchart LR
  A["物体几何、初态及手指级指令"] --> B["条件扩散生成身体、双手与物体运动"]
  B --> C["手指掩码编辑与指定触点优化"]
  C --> D["重定向成手–物交互先验"]
  D --> E["代理提出与修订接触程序"]
  E --> F["动力学随机化的数字孪生演练"]
  F -->|"成功率、接触统计与失败渲染"| E
  F --> G["复练候选后选定程序"]
  G --> H["浮动手或 G1 控制器执行"]
```

## 工程实践

先把“物体运动达标”“指定手指持续接触”“非指定部位不碰”分别记录，再评估程序通过率。论文的真机摆放由数字孪生根据无碰撞且可达的腕部姿态选站位，然后按骨盆坐标对齐；没有报告实机触点重规划。实验室接触资产、姿态标定和评测预算是结果的一部分。

比较演练开销时固定代理和候选库，并报告演练轮数。论文 §4.4 中，仿真 G1 在一轮、两轮和四轮演练的任务成功率分别为 25.0%、30.5% 和 42.2%。已选程序中只有 21% 直接使用生成触点；评估先验时还应记录它是否改变了候选排序或辅助手摆位。

### 源码运行时序图

**不适用**：官方入口 https://github.com/zyjOrz/FineDex 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Yujia Zeng、Yuxin Chen、Yuzhen Song、Runhan Huang、Chensheng Peng、Yiyang Shao、Koushil Sreenath、Masayoshi Tomizuka、Yilun Du |
| 机构 | 加州大学伯克利分校、哈佛大学 |
| 平台 | 浮动 Wuji 手、Unitree G1 + Wuji Hand 2.2 |
| 数据与基准 | ARCTIC 细粒度标注；FingerBench 分生成和机器人执行两轨 |
| 原文 | [arXiv:2611.34884v1](https://arxiv.org/html/2611.34884v1) · [作者项目](https://finedex.github.io/) |

## 实验与评测

| 条件 | 作者报告 | 怎么读 |
|---|---|---|
| ARCTIC 生成（表 1） | 双手 HOI FID 0.65，表中次优 1.51；全身 HOI FID 1.61，次优 2.32 | 相同数据切分和首帧条件下比较；不是物理执行成功率 |
| FingerBench（表 2） | 生成 Switch 83.9%，Still 100%，反事实触点 64.9%；浮动手 FC-SR/Robo-SR 21.9%/19.2% | 浮动手使用共同的搜索规划器；FC-SR 看指定指接触冲量占比，Robo-SR 限制非指定部位接触持续时间 |
| 仿真程序与演练（表 3a） | 直接重放浮动手/G1 为 6.2%/13.3%，FineDex（Astra）为 75.0%/42.2% | 不等于手指约束成功率。无先验的 Astra 为 68.8%/35.2%，显示大部分提升不应全归功于生成先验 |
| 指定手指（表 3b） | 只给手指指令时 FC-SR 19.4%，加入未编辑先验为 15.2%，加入对齐手指先验为 24.4% | 先验与指令冲突会拖累结果；40.3% 是对齐先验下的任务成功率，不是 FC-SR |
| 手指隔离与排他触点（表 5） | 单指动作达标率从单轨迹的 41.2% 到双轨迹的 92.5%，非指定指偏移从 11.9° 到 0.0°；完整触点目标的意外接触率仍为 41.5% | 0.0° 是生成轨迹的通道隔离，不表示实机没有串扰或额外接触 |
| 物体配置变化与真机（表 4、图 6） | 174 个已见物体的移位/尺寸/角度等变化配置跨平台汇总 54.8%，无先验 50.0%；固定放置的真机左手中指程序 5/5 | 不代表未见物体泛化；真机复用选定程序，不在线修正接触 |

## 与其他工作对比

- [EmbodyHOI](paper-embodyhoi.md) 用生成和推理引导合成全身交互；论文在共用切分和首帧条件下比较，FineDex 额外显式控制了指定手指、非指定接触与机器人可执行性。
- [ARCTIC](dataset-arctic.md) 是动作数据来源而不是执行策略；原始捕捉的人类动作不会自动满足反事实指令。本文在同一 FingerBench 机器人评测中以捕捉动作作先验的 FC-SR 为 6.2%。

## 结论

FineDex 的核心价值是把指令中的手指意图转成可验证约束，再按物理演练选取接触程序。

- 不直接重放生成运动，先核对机器人可达性和接触约束。
- 比较人–物先验时要保持代理、演练预算与抓握库一致。
- 真人运动的触点未必符合指令；与指定手指不对齐的先验可能比不用先验更差。
- 对真机泛化另做位置、尺寸及接触扰动实验，不能用固定配置的五次演示代替。

## 局限与风险

手指约束会降低总体任务成功，G1 的腕部跟踪和臂展仍限制执行。固定摆放五次成功不能外推到任意位姿和闭环扰动。**源码运行时序图不适用：** 截至 2026-11-30，[作者 GitHub](https://github.com/zyjOrz/FineDex) 仍只有 README，占位仓库无 Release；未看到实现、权重或 FingerBench 下载。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)：结合人形姿态、接触与可达性选择站位。
- [操作任务](../tasks/manipulation.md)：把完成任务与遵守接触过程分开评估。
- [机器人动作重定向](../methods/robot-motion-retargeting-workflow.md)：区分看似相似的运动与满足关节/接触约束的参考。

## 参考来源

- [论文原文归档](../../sources/papers/finedex_arxiv_2611_34884.md)
- [项目与开放状态归档](../../sources/sites/finedex-project.md)

## 推荐继续阅读

- [作者项目与演示](https://finedex.github.io/)
- [ARCTIC 官方项目](https://arctic.is.tue.mpg.de/)

---
type: entity
project_id: film-world-model
arxiv: "2612.24488"
project: https://filmworldmodel.github.io/
institution: Huazhong University of Science and Technology; Monash University; Shanghai University; Fudan University; Cornell University; University of Science and Technology of China; HappyWan Team, Alibaba Token Hub
tags: [paper, world-models, video-generation, simulation, scene-graph]
status: complete
updated: 2026-12-20
summary: "Film World Model 将小说编译成持续演化的故事图和可执行三维场景，让不同镜头观测同一段世界轨迹，再以几何代理、外观参考与文字合成影片。"
original:
  - ../../sources/papers/film_world_model_arxiv_2612_24488.md
  - ../../sources/sites/film-world-model.md
sources:
  - ../../sources/papers/film_world_model_arxiv_2612_24488.md
  - ../../sources/sites/film-world-model.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-simulation-scene-generation.md
---

# Film World Model：把电影作为可执行世界的观测 / Films as Observations of Executable Worlds

## 一句话定义

先让人物、道具和环境按同一个世界时钟演化，再从规定的机位和时间窗拍摄代理画面，最后把代理画面生成真实感影片；切镜头不会重新初始化世界。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| FWM | Film World Model | 从故事状态、世界执行到影片生成的框架 |
| LLM | Large Language Model | 从小说抽取证据、规划场景和表演 |
| MLLM | Multimodal Large Language Model | 观察视频与音频并输出带时间戳的评测答复 |
| FPS | Frames Per Second | 代理渲染或视频编码的帧率，不是物理或控制频率 |

## 为什么重要

如果镜头 A 已把首饰盒从柜子搬到桌上，镜头 B 应当读到桌上的同一个盒子，而不是按自己的提示词重画一个。FWM 把**故事状态、三维执行和所见画面**分开管理。镜头看不见的动作也可以改变世界，后一个镜头继承结果。

## 核心原理

1. **动态世界图：** LLM 统一人物、地点和道具的身份，提取事件、先决条件和效果，为事实保留原文证据、时序和有效范围。确定性状态机关闭失效事实、加入新事实、保留未改动事实；人物的回忆或信念不能直接写成当下世界事实。
2. **电影编译：** 全片用统一身份和离散外观变体。各场景从故事图初始化，编排动作、对白与镜头。编译器把事实变化绑定到动作完成时刻，对白长度约束动作时长，事件的先后与重叠由时间约束检查。银幕上的闪回顺序不覆盖故事时间。
3. **代理执行与合成：** Blender 白盒按时间表更新可通行路径、刚体位姿和运动学附着。道具在抓持时相对持有者保持位姿，放下后保留新位置。虚拟相机沿指定轨迹渲染同一世界，连续镜头可合为一个生成组。视频模型收到代理视频、对应状态的参考图及表演提示；白盒负责位置与状态，生成器补表情、局部运动和外观。

```mermaid
flowchart LR
    N["小说及片长、风格要求"] --> G["证据与有效期 → 动态世界图"]
    G --> C["全片身份 / 外观与场景编译"]
    C --> E["Blender：沿场景时钟执行事件"]
    C --> O["镜头时窗、机位和轨迹"]
    E --> P["共享三维世界的多机位代理视频"]
    O --> P
    C --> R["状态匹配的参考图和表演提示"]
    P --> V["分组生成并拼接影片"]
    R --> V
```

### 具体时间线：《项链》的首饰盒

| 源场景时间 | 代理剪辑时间 | 镜头 |
|---|---|---|
| 4–9 秒 | 0–5 秒 | C1 / 48 mm，请求与对话 |
| 9–20 秒 | 5–16 秒 | C2 / 25 mm，取出并放置首饰盒 |
| 20–23 秒 | 16–19 秒 | C3 / 38 mm，打开已在桌上的盒子 |

0–4 秒有人入场但未入镜。盒子在 16 秒离开柜子、20 秒放桌释放、23 秒开盖完成。论文附录 A.3 的代理长 19 秒、456 帧；生成视频为 449 帧/24 FPS，视频轨约 18.71 秒。画面与代理并不逐帧严格相同。

### 官方交互页能做什么

[交互控制台](https://filmworldmodel.github.io/#console)有《项链》五个预置场景，可拖动时间、选镜头、切换自由视角与机位视角，并对照代理视频与成片。选 C3 是跳到它的拍摄窗，不是把同一个时刻播放成任意新机位的成片。前端在已录制轨迹上取样，并按各镜头时间断点将成片播放时间映射回世界时间。**不会接收新小说、重编动作或生成新视频。**

```mermaid
sequenceDiagram
    actor U as 读者
    participant W as 网页控制台
    participant M as 已发布视频
    participant R as Three.js 视窗
    U->>W: 选择首饰盒、C3 或拖动时间
    W->>W: 读取预置场景和镜头窗，换算视频时间
    W->>M: seek 至代理或成片相应位置
    M-->>W: 回报播放时间
    W->>R: 映射场景时钟并采样已有轨迹
    R-->>U: 显示同一执行轨迹的自由视角或计划机位
```

## 评测与对比

| 评测 | 报告结果 | 口径 |
|---|---|---|
| SceneWorldBench | **88.53/100**，最强对照 FilmWorld 75.83；空间机动 94.00 | 20 个脚本、400 题；状态、交互、空间、镜头观测、叙事、身份一致性六维等权。五次是同一批固定成片重复评分，不是五次独立生成 |
| FilmEval-Hard | **89.32/100**，FilmWorld 86.36；角色一致性 94.38 对 85.09 | 五部小说，目标 10–16 分钟，按忠实度、一致性、呈现评分；时长不是运行耗时 |
| 人评 | **4.42/5**，FilmWorld 4.03 | 8 种方法 × 20 段成片，评审可读剧本、看不到方法名；自动与人评在 8 个方法均值上的 Spearman ρ=0.762，不意味着单题或单片一致 |
| 消融 | 移除三维代理，空间机动 **94.0→64.8**；去掉运动学附着，交互 **90.4→80.8** | 区分三维几何对路线约束与道具附着对交接连续性的作用 |

生成采用单轮、不事后返工的设置。视频组共享视觉生成工具，编程智能体使用各自语言骨干。SceneWorldBench 评分模型不读原剧本及答案，给视频证据时间窗；确定性评分器校验字段和答案，而非独立证明视频中的接触物理成立。图 14 中冬季院落 S05 的专项得分仅 40，六维均值领先不代表每个例子都领先。

## 工程实践

对机器人场景或 WAM 评测可借鉴**执行与观测分账**：例如在物体移交后让摄像机转走，再切回，分别检查仿真器里的物体持有者、最终位姿以及视频中的对应证据。为对象身份、状态变化完成时刻、相机外参和遮挡段保留独立日志。接触力、摩擦、抓握稳定性和实际执行成功率要另测，不能由视频观感反推。

## 局限与风险

- 代理使用粗几何与运动学约束，不精确求解手指接触、绳索张力或流体。附录展示了代理颜色/形状泄漏、人物互换、室内外或光照偏离；世界内部一致不保证原作解读正确。
- 附录 C.4 的 **22.9×** 是单段搬书样例中粗/细代理在 Apple M4 上的 Blender 渲染耗时差（0.065 对 1.486 秒/帧，各 18 次配对渲染），不是全流程加速。
- [项目主页](https://filmworldmodel.github.io/)的 Code 按钮注明仍在内部审查；未核实公开生成管线、权重或 SceneWorldBench 全量独立下载。交互前端可见不等于研究实现开源，未复现论文生成或评分。

## 结论

显式状态使后续镜头能继承同一世界已发生的变化，但合成视频仍可能偏离代理。对机器人更值得复用的是状态与观测的分离和可核验证据，而不是把电影代理当成物理真值。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：比较显式可执行状态与纯视频隐式状态。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：区分可观察的电影代理和支持控制、接触验证及重置的工程仿真场景。

## 参考来源

- [论文定版与附录核读](../../sources/papers/film_world_model_arxiv_2612_24488.md)
- [项目页与浏览器回放核对](../../sources/sites/film-world-model.md)

## 推荐继续阅读

先看论文图 7 和表 6，对照《项链》交互页的三个机位；再读附录 B.3 和 E.1，核对视频评分在物体位置、动作过程和真实接触三方面的证据边界。

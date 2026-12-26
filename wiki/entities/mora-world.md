---
type: entity
project_id: mora-world
title: MoRA-World
arxiv: "2612.40964"
project: https://morphi-ai.github.io/world-engine/
code: https://github.com/morphi-ai/MoRA-World
weights: https://huggingface.co/morphi-data/MoRA-World
tags: [paper, world-model, simulation, robot-learning, real-to-sim-to-real, bimanual]
status: complete
updated: 2026-12-26
summary: "Morphi 混合神经仿真结合 MiniMax H3 33B 与 L1–L4 几何指导、20D相机动作、视锥记忆和4步生成；OMP真实五任务均值18%→66%，十条件仿真与真机相关.980。训练推理代码和需申请的四适配器已发布。"
original: ../../sources/papers/mora_world_arxiv_2612_40964.md
sources:
  - ../../sources/papers/mora_world_arxiv_2612_40964.md
  - ../../sources/repos/mora-world.md
  - ../../sources/sites/mora-world-morphi.md
related:
  - ../methods/robot-simulation-integration.md
  - ../methods/robot-simulation-scene-generation.md
  - ../concepts/functional-taxonomy-world-models.md
  - ./minimax-h3.md
  - ./paper-triworldbench.md
  - ./paper-worldoracle.md
---

# MoRA-World：用仿真约束生成机器人视觉观测 | A World Robots Can Practice In

## 一句话定义

将物理仿真负责可执行运动/碰撞/物体状态，视频世界模型负责同步合成头部和双腕视觉观测；用一次示范生成多布局、纠错示范，再独立测真机与闭环结果。12月24日正式论文与12月23日代码发布替代早期仅演示的收录口径。

## 英文缩写速查

| 缩写 | 英文全称 | 意义 |
|---|---|---|
| OMP | One → Many → Photorealistic | 单示范经仿真规划扩成真实感多视图数据 |
| VR | Virtual Reality | 交互控制观察生成画面 |
| PRoPE | Projective Relative Positional Encoding | 相机相对投影位置编码 |
| LoRA | Low-Rank Adaptation | 低秩参数适配 |
| AdaLN | Adaptive Layer Normalization | 将动作注入每层的调制 |
| SGF | Self-Gradient Forcing | 后续生成损失经历史KV反传 |
| DMD | Distribution Matching Distillation | 分布匹配蒸馏 |
| ID/OOD | In-/Out-of-Distribution | 已见/未见条件 |

## 为什么重要

传统物理仿真有接触动力学但渲染昂贵，纯视频世界模型具真实感但可能在接触时凭空出现成功结果。MoRA-World允许在两者间按几何条件设计，明确划分几何、动作、观测以及真实验证；同样的物理轨迹可以随着渲染器升级而重新渲染。

## 核心原理

```mermaid
flowchart LR
    A["初始 RGB、场景 caption"] --> D["H3 33B 冻结主干和 LoRA"]
    B["左右手 20D 相机相对动作"] --> D
    C["L1 夹爪到 L4 物理场景渲染"] --> D
    P["Camera PRoPE 和视锥记忆"] --> D
    D --> E["头部和双腕同步 RGB"]
    E --> F["策略观察并输出下一步"]
    F --> G["物理仿真更新几何"]
    G --> C
    F --> B
```

- 统一动作：左后右，各10维=[相邻帧3D平移、6D相对旋转矩阵前两列、**下一帧**开度]；每个eef先转当前头相机系，未使用相机运动补偿；未用侧zero与有效mask，头/基座运动另用Camera PRoPE。Stage2平移std3.171mm/frame，6D旋转和开度单位尺度。
- L1夹爪轨迹投影（不需要物理引擎）；L2加无纹理机械臂；L3加运动物体；L4加全部环境几何。三视图输入必须按内外参与时间对齐。L1没有完整物体物理约束，不能把视频生成推导为力学仿真。
- H3 33B冻50层，LoRA2.08B+Action AdaLN0.51B。24通道时空VAE，17 RGB帧=5 latent，24fps下0.71s；3-view T型排列576 token/latent，相对原网格省11.1%。128维注意力头按96 MM-RoPE和32 Camera PRoPE分配。不同视图相机几何在8个4维projective块中注入。
- 当前首5 latent sink和最近20 latent（68 RGB帧）窗口；历史被赶出后按视锥起/中/终重叠0.1–5m、覆盖变化、相机距离、冗余和时间权重取最多5条。历史视觉不是显式动态物体状态，旧物体的位置可能过时。
- 5阶段：5174.9h 73帧预训练39.5k步；分支多视图158帧13.3k和因果7k；从因果分支再进行memory2.4k+2k与自生成SGF+DMD蒸馏约500–700 outer iterations。SGF让后来chunk的训练梯度流过前面KV写入，区别纯教师强制；约30→4步生成。

## 工程实践

### 数据生成和仿真循环

```mermaid
flowchart TD
    A["一个真实示范、相机和机器人标定"] --> B["Coding Agent 提取接触序列程序"]
    B --> C["采样布局、IK、碰撞和物体约束"]
    C --> D["PhysX 独立两次执行验证"]
    D -->|失败| B
    D -->|达标| E["L4 三视图白模及机器人状态动作"]
    E --> F["MoRA-World 渲染并裁去 47 初始帧"]
    F --> G["对齐三路 RGB 和 14D 状态动作"]
    G --> H["策略训练和真机测试"]
    H -->|失败状态重建| B
```

OMP使用250Hz物理步长4ms、50Hz关节命令（decimation=5），典型50候选布局；两次新初始化仿真均通过才收录。47帧初始化插值先实现原图布局到新布局，裁去初始与末端padding后以LeRobot核验动作时间戳。真实失败的状态重新重建/replan，生成校正示范。操作任务不是自由空间视频的同义词。

### 真实公开输入与发布

| 字段 | 实际接口 |
|---|---|
| Reference | 158帧 RGB video、camera.npz、prompt、20D action.npy、同步白模reference_render.mp4 |
| Conv3D | 153帧默认（亦可158）、相机、prompt、绝对20D eef.npy或预生成action_map |
| 相机约定 | OpenCV c2w，米，动作末行padding zero |
| 生成接口 | python run.py bi/ar/dmd infer；训练同CLI，check仅DMD |
| 输出 | BI MP4、AR rollout.pt + retrieval.json、DMD latents safetensors 后VAE解码 |

公开代码 Apache-2.0，四模型适配器（Action Map BI/DMD各6.35GB、Reference BI/DMD各5.18GB）需在HF申请，且另需MiniMax H3 33B对应基座及依赖；权重是H3 Community许可证含地域限制，不能称Apache权重。源码`ar/rollout.py`只把实际观察前缀置入生成条件、移除目标RGB；Conv3D仅最近五块而无retrieval；单GPU DMD公开入口为shared student，并非论文双专家实时服务。多视图公开代码固定focal-only K，与论文一般K表述有边界差异。实际核验11文件AST及10个原numpy函数合成CPU断言（动作、标定缩放、近远视锥筛选与未来泄漏守卫），未运行GPU。标定、OMP资产与端到端VR/真机系统仍需自行准备。

### 数据量

| 数据池 | 规模（作者） |
|---|---|
| 预训练90%去重视频 | 5,174.9h / 8.107M窗，8数据源、7平台+人手 |
| L2–L4白模 | 约395h、29k episodes |
| 视角记忆 | 583.8h、70,675 clips |
| 失败、扰动与探索 | 134.93h、42,005 episodes，29,090严格非成功 |

后3池与原始数据可能重合，非可相加独立时数或公开完整训练集。

## 评测与结果

| 作者报告 | 条件 |
|---|---|
| 单视图67.0fps | 两Blackwell、720 replay chunks、TAEH3 253.7ms p50 |
| 实时VR 24fps | 部署用24fps；单独45fps测试真实控制器→显示 p50 663ms、p95 669ms |
| 三视图48.23fps中位数 | 首块4步其余3步、1近期/1记忆、10训练候选clips；标准四步27.79fps |
| ManipArena-100 | 18.74dB PSNR、.7374 SSIM、.2340 LPIPS、30.93 FID、197.53 FVD；100视频 |
| TriWorldBench val100 | 56.92 vs OpenDW55.44；后者三视图一致性、任务对齐和motion质量领先 |
| 相机跟踪 | 自建104条：memory rotation 28.57°→13.82°；SANA hard 63.31°→52.25° |
| 真机 OMP | 五任务平均18%→66%，各10次 |
| 仿真-真机 | 87组配对、10条件成功率 r=.980，MAE3.7个百分点 |

区分生成吞吐、播放帧率、用户实时响应时延、物理积分频率。WorldOracle本地20 validation与官方80测试结果不能直接比较，另在同20上选择重叠帧参数。回忆场景外观本体为定性展示；相机位置误差基于Pi3X估计与相似变换对齐。相关性是10个条件的成功率、不是逐trial证明，也没有证实同任务多个策略排名一致。

桌面YAM每任务25 real或25 OMP，混合25+25果10/10、瓶8/10；drawer额外9纠错后8/10，real4/10。移动π0.5基座已有132h实机数据，分别用42/90 OMP轨迹全参微调5k/10k步，不空桶成功0→6/10，先扶正倒桶0→4/10（拾起率与完成率非一回事）。

## 对比与选型

| 方案 | 适用边界 |
|---|---|
| 传统物理仿真 | 可测接触状态和物理约束，照片级视觉制作成本高 |
| 纯动作条件视频世界模型 | 轻量化视觉预测，成功幻觉和跨视角/长轨迹漂移 |
| MoRA-World L1 | 只从夹爪轨迹、相机、初图生成外观；适合体验和探索 |
| MoRA-World L3/L4 + PhysX | 将物理交互与观察生成分开，适合有可校验场景/标定的闭环测试、OMP |

## 结论

最实用的思路是把机器人接触和布局合法性留给可验证的物理程序，让生成模型扩展真实感的视觉监督。数据生成和闭环评测是不同的实验，分别看真机成功率和配对条件统计。

## 局限与风险

- 旧记忆可能包含已移动物体，生成的接触位置和视觉不等于真实力学。L1只能做视觉推演，三视图仍有漂移。
- OMP重用已知接触程序，面对可变形对象需要新的反馈规划；五任务/每项10次是小规模验证，不代表任意机器人或任务。
- 18→66%是五任务作者均值，.980是10条件成功率相关，不验证普适的策略选择排序。
- 代码可读而模型需申请；完整训练集、物理任务与实时VR/真机集成并非开箱即用。RTX3070 8GB不能直接承诺运行H3 33B。
- 没有独立GPU和真实机器人复现；早期站点记录和新发布标记已明确分开。

## 关联页面

- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [世界模型功能分类](../concepts/functional-taxonomy-world-models.md)
- [MiniMax H3](./minimax-h3.md)
- [TriWorldBench](./paper-triworldbench.md)
- [WorldOracle](./paper-worldoracle.md)

## 参考来源

- [技术报告 v1（含A–C）](../../sources/papers/mora_world_arxiv_2612_40964.md)
- [公开实现、训练、模型权重与核验](../../sources/repos/mora-world.md)
- [作者项目页与历史发布记录](../../sources/sites/mora-world-morphi.md)

## 推荐继续阅读

- [仿真场景生成](../methods/robot-simulation-scene-generation.md)：物理资产与视觉外观分别如何验证。
- [机器人仿真集成](../methods/robot-simulation-integration.md)：频率与动作时间戳和闭环验收。

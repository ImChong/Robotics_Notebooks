---
type: entity
project_id: memseek
title: "MemSeek: Learning Whole-Body Search and Spatial-Memory Recall for Humanoid VLAs"
arxiv: "2612.36166"
project: https://dscho1234.github.io/MemSeek/
dataset: https://huggingface.co/datasets/sehoonha/memseek-dataset
tags: [paper, humanoid, vla, active-perception, object-memory, loco-manipulation, unitree-g1]
status: complete
updated: 2026-12-29
summary: "MemSeek 以地图锚定的 3D 对象记忆和目标选择触发门控，让记忆专家在远距、视野外目标召回时接管身体与视线的动作流，而双手仍由 π0.5 视觉路径控制；G1 初步试验；38任务2167回合数据公开，代码及权重待发布。"
original:
  - ../../sources/papers/memseek-arxiv-2612-36166.md
sources:
  - ../../sources/papers/memseek-arxiv-2612-36166.md
  - ../../sources/sites/memseek.md
  - ../../sources/datasets/memseek-dataset.md
related:
  - ../methods/vla.md
  - ../methods/whole-body-motion-tracking.md
  - ../tasks/loco-manipulation.md
  - ./paper-wholebodymem.md
  - ./paper-pot-vla.md
  - ./paper-halomi-humanoid-loco-manipulation.md
---

# MemSeek：融合主动搜索与空间记忆的人形全身 VLA

[论文 arXiv:2612.36166v1](https://arxiv.org/abs/2612.36166v1) ｜ [官方项目与视频](https://dscho1234.github.io/MemSeek/#videos) ｜ [项目 PDF](https://dscho1234.github.io/MemSeek/MemSeek.pdf) ｜ [公开数据](https://huggingface.co/datasets/sehoonha/memseek-dataset)

Georgia Tech、KAIST、Fulton Science Academy Private School、Keimyung University、ETRI、Neuromeka 合作，Daesol Cho 等，2026-12-22 arXiv v1。作者将结果标为**初步试验**，项目页有后续补充数据；不能把项目页更新结果当作 arXiv v1 的正式评测。

## 一句话定义

对看不全的房间，用视觉 VLA 主动寻找从未见过的物体；若目标先前已见但现在出视野，门控把下肢、腰、颈和骨盆朝向的动作生成切换到显式空间记忆专家，手臂与手部仍由视觉路径产生。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作 |
| VLM | Vision-Language Model | 视觉语言模型 |
| SLAM | Simultaneous Localization and Mapping | 同时定位与建图 |
| FM | Flow Matching | 流匹配 |
| RTC | Real-Time Chunking | 动作块连续化 |
| WBC | Whole-Body Control | 全身控制 |

## 为什么重要

人形移动操作的相机不能同时看见取物点和放置点。单纯把对象信息拼进 VLA 并不保证策略真的使用它；MemSeek 在生成动作的去噪过程明确将身体和视线分配给适合当下信息来源的路径。论文在两种镜像的记忆输入上固定图像，测试身体是否转向相反方向，区分“记忆存在”与“动作受记忆影响”。

## 核心原理

### 三个阶段、两个专家

- **外部对象记忆：** stereo-inertial ORB-SLAM3 给相机当前 SE(3) 位姿；Boxer 在固定世界地图存最多 64 个对象 3D box。逐帧将箱体转到当前相机坐标系计算 36 维几何（角点、中心、尺寸、姿态）和水平距离、角度、可见标志。最后一次可见帧的区域 DINOv3 / SigLIP 平均特征用于重识别和语言匹配。出视野保留；旧 box 投入视野却未检测到时移除。移动目标、遮挡与漏检可能造成陈旧或误删。
- **视觉路径：** π0.5 的 VLM/动作专家，颈部图像、指令、机器人本体状态和 6 帧每秒间隔历史；目标头以最后指令 token 查询对象 token，softmax 附加「无目标」常数零 logit，argmax 选择目标；phase 头预测 search/recall/act、9 方向扇区和 4 距离桶。动作专家通过 AdaLN 条件接入阶段与目标位置，训练包含 flow matching、RTC 及加权分类损失（λ=0.001）。
- **记忆路径：** 复制视觉动作专家，输入当前关节/本体、历史状态摘要及目标分布前 5 个对象（含概率），不读图像或指令。先生成未来 16 个时间点（Δ=0.2 s，3.2 s）的各对象在未来相机坐标系中的中心与水平角，再把生成的几何计划读回，预测身体及视线的动作去噪速度。视觉路径训练后冻结，第二阶段单独训练记忆计划和身体视线的 FM 损失。

### 门控规则和输出

```mermaid
flowchart TD
  A["颈部图像与本体状态及指令"] --> B["视觉路径选择目标"]
  C["世界坐标系对象记忆"] --> B
  C --> D["前五候选与本体历史"]
  B --> G{"已知目标不可见且水平距离大于1米"}
  G -->|"否：搜索、动作或近距召回"| V["视觉专家全部动作"]
  G -->|"是：远距召回"| D
  D --> P["预测未来相机坐标系中对象几何"]
  P --> M["记忆专家身体与视线速度"]
  B --> H["视觉专家手臂与手速度"]
  M --> F["联合流匹配速度积分"]
  H --> F
  V --> F
  F --> O["50步动作块"]
  O --> T["SONIC 全身运动跟踪器与其他关节控制器"]
```

每个 action chunk 计算一次门控 γ = 1[目标非空、box 不在图像内、水平距离 >1 m]。注意**不是仅看 phase 分类，也不是整块动作在两个专家间切换**：γ=1 时仅身体/视线维度的速度来自记忆路径，手臂/手始终来自视觉路径。每一个 FM 积分步视觉专家仍读包括记忆路径身体维度的整个噪声动作块。γ=0 时全部由视觉专家生成。论文没有给具体去噪步数、推理 Hz、通信或电机伺服频率。

## 工程实践：输入输出及公开数据

| 项 | 论文口径 |
|---|---|
| 本体 | Unitree G1 29 身体关节、两只 6-DoF 手、2-DoF yaw/pitch 颈部 ZED Mini |
| VLA 输出 | 每步 47 维 = 29 身体关节目标 + 12 手 + 2 颈 + 4 维骨盆 quaternion；50 步一个 chunk |
| 低层执行 | 腿、腰、骨盆由引用的 SONIC 全身 tracker 跟踪，其他关节由关节控制器跟踪；不等同于 VLA 直接输出电机力矩 |
| 计划辅助监督 | 16×0.2=3.2 s，未来相机姿态记录构造 top5 对象几何目标；不等于 VLA 每次执行 3.2 s |
| 数据集 | VR 头随动颈相机，38 项、2,167 episodes；论文约60 h，实际公开 meta 总 6,523,199 frames 和 30 fps（60.400 h 名义时长），非策略频率 |

**数据接口实证：** HF 固定 [51c87be](https://huggingface.co/datasets/sehoonha/memseek-dataset/tree/51c87beda95eaabb54b60996e6090687365146a5) 公开非 gated，物理存储 API 报 326.55 GB；LeRobot v2.1 按 38 任务分目录，2,167 份数据、视频及 aligned extras；目标/phase、相机轨迹、子任务标注、DINOv3/SigLIP 特征公开。许可 README 明写 TBD，勿视为商业许可。

| 真实数据字段 | 维数 |
|---|---:|
| observation.state | 76（29关节角 + 29速度 + 骨盆quat4 + 手12 + 颈2） |
| action.measured_state | 65（29关节角 +29速度+quat4+基座角速度3） |
| action.latent_state | 64（已录制 whole-body controller latent） |
| action.hand_action | 12 |
| action.camera_action | 2 |

这些是**公开数据记录**而非论文 47-D VLA 目标的直接同一字段；训练预处理和坐标/关节语义须匹配。实际读完 38 个 meta/info.json 发现 38 个文件声明的 features 都未列 hand_action / camera_action，三种 schema 各抽一份实际 parquet 均有对应字段。37任务是 376×672，另一个网球拍移至黑椅任务 720×1280。10 任务还含 raw 双字段。三条实读数据共9,951行全部 5 个动作/状态字段维数与有限值校验通过；毛巾第0回合3,061帧的动作、phase、相机、子任务标注索引完全对齐。详见数据归档。记录 30 fps 不等于 VLA/Tracker 的运行频率。

**源码运行时序图不适用：** 项目页 Code soon；同名公开 [项目 Git](https://github.com/dscho1234/MemSeek/tree/08745b718e53b69e1798db2c65c96dda171f0c59) 只包含 Astro 展示站、PDF、图和视频，没有学习/部署源码；官方策略权重未确认发布。上述图由论文 Fig. 2 / Eq. 1–4 整理，不是可运行调用链。

## 评测结果与基线对比（作者报告，分版本）

| 证据 | 条件 / 指标 | 结果 |
|---|---|---|
| arXiv v1 §III-B | 毛巾桌首次搜索，MemSeek vs scripted scan | 中位20.6 vs34.2 s，−39.8% |
| v1 N（未见篮子） | 拿取后面对篮子 | 23.4 vs30.3 s，−22.8% |
| v1 P（先见过篮子） | 无需先扫描即返回 | 66.7 vs25.0% (π0.5)；N为20.0 vs16.7% |
| v1 离线记忆镜像 | held-out 示范，同图镜像记忆目标后反转身体转向 | 79.5 vs1.6%（关闭门控的视觉路径） |
| v1 P 左/右篮子 | 向篮子转并最终面对篮子 | MemSeek 76.5/71.4%，视觉路径16.7/87.5%（明显固定右偏） |
| v1 H（遮挡） | 拿取后篮子重新进入视野 | 39.0 vs108.8 s（π0.5），−64.2% |

v1 定量为一项毛巾放篮初步真机实验，未报告每组样本数或完整任务成功率；GR00T / OpenHLM、M（移动篮子）全对照写在未来工作。图1有移动两次后找回并放入视频展示，不能替代控制条件实验。

**截至 12-29 官网新增图：** 主动搜索图（作者项目更新，并非 v1 表格）毛巾中位 20.4 vs31.7/40.7/38.9 s，玩偶18.1 vs38.0/41.4/39.8 s（对照 scripted、π0.5、GR00T）；H 毛巾最终重新进入视野88.2 vs66.7%（π0.5），玩偶90.5% (中位46.0s) vs30.8% (π0.5)、0%（scripted）。M 的4.5/17s及3s为特定视频示例。未公开各组 N、完整任务成功率或可复算评价脚本；不能把可见率当抓放成功率。

## 结论与局限

- 明确的记忆接管动作通道比只加 token 更能改变远距转身；独立验证应固定相同视觉与起点、镜像目标、看最初步态/颈动作，再检查任务完成。
- [WholeBodyMem](./paper-wholebodymem.md) 使用关键帧和物体事件，MemSeek 用地图中的度量 3D 对象和动作速度门控；[POT-VLA](./paper-pot-vla.md) 强调共享对象 token 与谓词验收；[HALOMI](./paper-halomi-humanoid-loco-manipulation.md) 是主动感知的人类示范路径。
- 当前公开数据可用于独立研究；源码、权重、完整训练/部署过程仍待发布。本文原文核对、公开数据小样本验证不是复现策略/真机。没有证据证明取放成功普遍提升或能跨本体直接部署。

## 关联页面

- [VLA](../methods/vla.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [移动操作](../tasks/loco-manipulation.md)
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md) — 检查物体观测如何进入三维记忆，以及检索结果何时触发身体转向。
- [WholeBodyMem](./paper-wholebodymem.md)
- [POT-VLA](./paper-pot-vla.md)
- [HALOMI](./paper-halomi-humanoid-loco-manipulation.md)

## 推荐继续阅读

- [移动操作纵深](../../roadmap/depth-loco-manipulation.md)：统一全身策略与记忆。
- [官方数据与实际字段核查](../../sources/datasets/memseek-dataset.md)

## 参考来源

- [原论文归档](../../sources/papers/memseek-arxiv-2612-36166.md)
- [项目页及新增图表核查](../../sources/sites/memseek.md)
- [数据集固定版本核查](../../sources/datasets/memseek-dataset.md)

---
type: entity
project_id: egohoir
arxiv: "2612.20864"
project: https://egohoir.github.io/
code: https://github.com/EgoHOIR/EgoHOIR
venue: "arXiv v2 (2026-12-17)"
status: complete
updated: 2026-12-29
tags: [paper, egocentric-video, hand-object-interaction, 3d-reconstruction, benchmark, dexterous-manipulation, real2sim]
summary: "面向第一人称视频的手物联合重建评测，522段四来源固定总体；从RGB+物体名恢复手关节、物体网格与6D轨迹，联合统计几何门控、手物相对误差及有效覆盖率。"
original:
  - ../../sources/papers/egohoir-2612.20864.md
sources:
  - ../../sources/papers/egohoir-2612.20864.md
  - ../../sources/sites/egohoir.md
  - ../../sources/repos/egohoir.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/object-6d-pose-estimation.md
  - ../methods/toporetarget-interaction-preserving-dexterous-retargeting.md
  - ./paper-do-as-i-do.md
  - ./roboskills.md
---

# EgoHOIR：第一人称视频手物交互联合重建基准 / A Benchmark for Hand–Object Interaction Recovery from Egocentric Video

[论文 v2](https://arxiv.org/abs/2612.20864v2) · [官网与演示](https://egohoir.github.io/) · [官方评分工具](https://github.com/EgoHOIR/EgoHOIR) · [排行榜](https://egohoir.github.io/leaderboard.html) · [提交入口](https://egohoir.github.io/submit.html)

## 一句话定义

EgoHOIR 将第一视角手与单个刚体物体的三维几何、运动及**相对位置关系**一起评估，用固定总体分母惩罚缺失输出，揭示仅凭手或物体单项误差无法判断真实操作数据是否可用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| HOI | Hand–Object Interaction | 手与物体交互 |
| MPJPE | Mean Per Joint Position Error | 手关节平均位置误差 |
| ICP | Iterative Closest Point | 迭代最近点配准 |
| CD | Chamfer Distance | 对称表面距离 |
| H95 | 95th-percentile Hausdorff Distance | 双向95百分位表面距离 |
| FPS | Farthest Point Sampling | 最远点采样（此处非帧率） |

## 核心信息

- 作者：Junzhe Wu、Mingrui Yu、Tiao Tan、Zheng Li、Jiaqi Sun、Bokui Chen、Xingxing Zuo、Hanqing Cui、Yufei Jia；清华、UC Berkeley、香港科技大学（官网标广州）、Motphys、MBZUAI。
- arXiv v2 2026-12-17，21页正文及附录 A–K；2026-12-29 已开放工具与排行榜赛道，代码 MIT，不包含第三方数据资产或官方 GT。
- 522片段/75,391帧，HOT3D 281、HOI4D 133、H2O 60、FPHA 48；50个按数据来源分开计的类别，181单手/341双手标注片段（不等于独立验证的单双手操作）。478片段150帧、44个FPHA短片段。仅单个刚体；25候选数据源筛至4个。
- 官方 Native 输入 RGB + 官方物体名（hand-only 仅 RGB），不提供 GT 内参、mask或CAD；诊断 object-grounded 加人工核验 mask，与官方榜单分开。当前源码另外有 Lite 80（20×4）与 Stereo 20 HOT3D（同步灰度双目、时间戳、校准和物体名）。每赛道独立排名，不能将 stereo 的特权校准与 native RGB 混用。官网 registry 四赛道开放人工提交，object-grounded 为论文诊断榜，不开放在线提交 API。

## 为什么重要

从人类操作视频构建 real-to-sim 训练数据时，手和物体分别重建看起来合理，不代表握持关系、接触或相对运动正确。数据清洗不仅要看成功样本误差，还要将缺失和失败样本纳入母集，并记录处理耗时。

## 流程总览

```mermaid
flowchart TD
  A["第一视角视频与物体名"] --> B["恢复左右手关节、物体网格和逐帧6D位姿"]
  B --> C["格式/坐标/有效性检查"]
  C --> D["锚帧与GT做PCA、尺度搜索和trimmed ICP"]
  D --> E{"几何门控通过？"}
  E -->|否| Z["固定分母，零分"]
  E -->|是| F["50个GT表面采样点与Hungarian匹配"]
  F --> G["原预测轨迹中计算物体与手物误差"]
  C --> H["独立手关节误差与覆盖率"]
  G --> I["按固定总体聚合 S = a × q"]
  H --> I
  Z --> I
```

## 核心机制

1. 输出统一度量相机坐标系（米），手点 `hand_joints[T,2,21,3]` 与 `hand_valid[T,2]`，按左/右槽位；HOI 加 `object_vertices[V,3]`、`object_faces[F,3]`、`object_pose[T,4,4]`、`object_valid[T]`。物体网格局部坐标，逐帧位姿落入相机；Stereo 使用未旋转左相机1201-1、150时间步。无 GT 相机对齐或尺度作弊。
2. 锚帧用 PCA、有限各向异性尺度搜索与保留最近85%对应的 ICP；通过条件：对称 CD≤5mm、双向 H95≤10mm、10mm覆盖≥95%双向、尺度与RMS半径比例0.90–1.10、有效坐标及正深度。配准只用于门控和对应建立，**原始预测位姿与几何仍用于误差计算**。
3. 固定种子50个 GT 表面点，Hungarian 一对一匹配预测表面、重心坐标保存对应，再各自按原始物体位姿传播。DN 衡量绝对表面位置（形状与pose）；DV 衡量点间位移向量（平移不变、旋转/形状敏感）；DL 衡量点间长度（刚体位姿不变）。DHO,V 与 DHO,L 比较手关节到物体对应点的相对向量与距离；不是直接测接触力、穿透深度或拓扑。
4. 每指标 acc=max(0,1−error/cap)。HOI 五指标 cap 450/200/50/400/350mm；对象gate拒绝或缺失为零，缺手但物体通过时保留物体三项，两个交互项计零。Hand-only 用全局与腕相对MPJPE（cap 300/100mm），按标注手帧实例加权；HOI 每clip等权。总体 S=(ΣwAiQi)/(Σw)=a×q；a是有效覆盖、q是有效样本条件质量。

## 实验评测与基线对比

作者 v2 表1–4，未独立复现实际基准：

| 设置 | 对象门控通过 | 条件质量 q | 固定总体 S | DHO,V / DHO,L (mm) |
|---|---:|---:|---:|---:|
| CHORD e2e | 275/522 (52.7%) | .512 | .270 | 249.9 / 156.8 |
| DAI e2e | 127/522 (24.3%) | .645 | .157 | 158.5 / 97.0 |
| CHORD og | 331/522 (63.4%) | .497 | .315 | 256.3 / 157.6 |
| DAI og | 330/522 (63.2%) | .649 | .410 | 155.2 / 91.7 |

- CHORD 端到端覆盖更广；DAI 在共同通过的104个clip（交互有效103）仍降低DHO,V 86 mm（95%配对bootstrap CI −131至−48），非单纯选择偏差。DAI定位失败290，给相同mask后仍有172几何拒绝、20执行失败。CHORD 5/8个端到端/诊断门控通过clip缺有效手物交互，两项零分。
- 单独手估计：DAI手分 .59（覆盖96.5%）；ACE-Ego-Hand全局MPJPE 116.9mm但覆盖59.8%；Dyn-HaMR腕相对26.8mm而全局376.7mm。HaWoR使用GT内参，诊断 .644 不参加官方手榜排名。
- 80片段探针：AGILE 57/80（71.3%）、S .373；RoboSkills 25/80（31.3%）、S .22，较好条件误差 124.1/60.6mm；AgentSTAR 20片段物体键帧诊断（19可评）v2 median DV 25.4mm，官网概述显示35.3mm，口径/版本未统一，以论文 v2 表S11标注；其输入含mask和相机信息，不能与完整轨迹比较。
- 单RTX5090 吞吐：单手估计8–188 clip/h，CHORD4.7、DAI0.58、AGILE0.36；不是在线控制频率。即便低于中位物体位置误差，交互向量误差中位数仍77–134mm。
- 附录24组归一化cap扰动中S排名全部保留，K=20/50/100/200/500排名不变；联合放宽gate到7mm/14mm/90%新增171个通过输出但汇总顺序不变。不是保证任意数据或评价条件都稳定。

## 结论

**高质量手或物体重建不能替代手物相对几何与固定母集的联合验收。**

- 若给仿真生成数据，物体门控通过只是几何先决条件，不等于接触正确或机器人可执行。
- 分开观测覆盖率、条件质量、总体分数和处理通量；不能只比较有效样本误差。
- GT mask诊断显示物体定位是瓶颈之一，随后几何与动作一致性仍需改进。
- 以相同源片段、时间索引、左右手槽位与相机坐标评测，缺失结果不得直接删出总体。
- 尚未评估多刚体/铰链物体、物理接触力、网格水密性和下游真机策略学习。

## 源码运行时序图

固定 [3b49b85](https://github.com/EgoHOIR/EgoHOIR/tree/3b49b85bf84b893eff61ec81b09a847fcb1ab983) 的 pyproject CLI 与 evaluator：

```mermaid
sequenceDiagram
    participant D as datasets.prepare / verify
    participant P as 模型预测 NPZ
    participant V as validate_predictions
    participant Z as pack_submission / validate_submission
    participant E as evaluate_benchmark / evaluate
    participant R as registration / metrics
    participant S as scoring.score_population
    D->>P: 固定TSV、视频和对象名
    P->>V: 每slice一个NPZ，形状、数值及有效掩码检查
    V->>Z: 校验并封装ZIP，声明训练数据
    Z-->>E: 固定母集与获授权GT（组织者）
    E->>R: 逐clip读预测和reference
    R-->>E: 手误差、几何gate与相对关系指标
    E->>S: 包括失败及缺失clip
    S-->>E: a、q、S、per-clip与汇总JSON
```

## 工程实践

- MIT 工具代码、不分发第三方GT与视频；HOT3D自动取得，HOI4D/H2O/FPHA按来源许可/请求渠道获取。锁定 Python≥3.12、NumPy2.5.4/jsonschema4.26；评测额外SciPy1.18.1/trimesh5.2；ffmpeg/ffprobe用于数据准备与验证。官方成绩由组织者计算，局部评估使用有权访问的reference JSONL。
- 实测固定仓库三 manifest SHA256 与文档一致，522/80/20行（75,391/10,706/3,000帧）。41 Python AST，131 个提交/规格单测及21项纯评分单测通过（本机较低NumPy/SciPy版本、缺trimesh，未执行完整几何注册/全基准）。首次测试遭遇临时磁盘空间不足，切换自有工作目录后通过；不是模型成绩。
- 模型输入、缺失/非法预测、预测包限制和官方GT须分别管理；不实际提交榜单，不声称复现作者全库结果。

## 局限与风险

四来源单刚体、镜头和目标类别不平衡；模型训练集重叠无法完全排除。Agentic 探针小样本、RoboSkills远程推理日志不齐。真实机器人还需碰撞、接触、动力学与动作重定向验收。

## 关联页面

- [三维视觉重建](../methods/visual-3d-reconstruction.md)
- [6D 物体位姿估计](../methods/object-6d-pose-estimation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 分别考察手物几何重建质量、可用覆盖率和下游任务成功率。
- [TopoRetarget](../methods/toporetarget-interaction-preserving-dexterous-retargeting.md) — 下游保持接触的动作重定向
- [Do as I Do](./paper-do-as-i-do.md)
- [RoboSkills](./roboskills.md)
- [具身数据纵深](../../roadmap/depth-embodied-data.md)

## 参考来源

- [论文原文及核对](../../sources/papers/egohoir-2612.20864.md)
- [项目页与榜单](../../sources/sites/egohoir.md)
- [代码、协议与单测](../../sources/repos/egohoir.md)

## 推荐继续阅读

- [论文 v2](https://arxiv.org/pdf/2612.20864v2)
- [官方协议](https://github.com/EgoHOIR/EgoHOIR/blob/main/docs/protocol.md)

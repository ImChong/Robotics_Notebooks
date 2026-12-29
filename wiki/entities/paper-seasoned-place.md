---
type: entity
project_id: seasoned-place
tags: [paper, slam, mapping, benchmark, dataset, embodied-ai, spatial-memory, scene-understanding]
status: complete
updated: 2026-12-28
arxiv: "2612.41439"
project: https://seasoned-place.github.io/
code: https://github.com/JeonghwaHeo/seasoned-place
repository_owner: JeonghwaHeo
dataset: https://huggingface.co/datasets/Y-Jang/seasoned-place
original: ../../sources/papers/seasoned-place-arxiv-2612-41439.md
sources:
  - ../../sources/papers/seasoned-place-arxiv-2612-41439.md
  - ../../sources/sites/seasoned-place.md
  - ../../sources/datasets/seasoned-place.md
  - ../../sources/repos/seasoned-place.md
related:
  - ./paper-conceptgraphs-open-vocabulary-3d-scene.md
  - ./orb-slam3.md
  - ./paper-lt-mem.md
  - ../methods/robot-navigation-workflow.md
  - ../tasks/vision-language-navigation.md
summary: "180 次两真实房间重访、362 实例的长期场景变化 benchmark：CT1/2 构建并关联地图，ST1/2/3 检验历史、时刻、事件对变化识别、未观测对象位置及活动推断的价值。"
---

# Seasoned Place：面向熟悉场所的长期空间理解基准

## 一句话定义

让机器人不只是记住“东西在哪里”，还评估它能否从同一场所的多次重访中预测“什么时候、为什么会换位置”，并识别新变化。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CT | Conventional Task | 常规建图及跨会话变化识别 |
| ST | Seasoned Task | 借助累积历史完成的任务 |
| SLAM | Simultaneous Localization and Mapping | 同步定位与建图 |
| ICP | Iterative Closest Point | 点云迭代配准 |
| APE / RPE | Absolute / Relative Pose Error | 全局/相对轨迹误差 |
| ID / OOD | In-distribution / Out-of-distribution | 原始规律时序/刻意打乱时间与事件对应 |
| BA | Bundle Adjustment | 联合优化相机和地图点 |

## 为什么重要

长期地图工程的难点不是把最近的图像写进地图，而是同时保留跨次访问对象身份、变化原因和观测覆盖边界；否则一次遮挡会被当成删除，时间规律也可能成为错误捷径。Seasoned Place 将“构建历史”的误差与“利用已知历史”的误差分开测量，对服务机器人找物、动态地图与空间记忆有直接启发，但不等同于已能自主整理房间。

## 核心原理与流程总览

首尔大学与 KAIST 的实验数据包含119次办公室重访、61次会议室重访，共180次 sessions、362个对象实例、15种事件及5,477条变化记录。手持阵列用 D455（30Hz RGB-D）、OS1-64（10Hz LiDAR）与IMU。359次 SEMI/SPARSE 公开 capture 约605K RGB-D帧、5.6h。事件按脚本复演并在活动后记录；DENSE 用于真值构建不发布。

设 S_i=(t_i,O_i) 为时刻及实例集合，每个实例含 ID、类别、6DoF 位姿及几何；历史 H 为通过事件序列 E 连接的地图链。跨次关联 C_ij 和变化 ΔS_ij 经对齐后满足 S_j = S_i ⊕ ΔS_ij（变化记录可包括状态和几何变化；当前 CT2 评分不覆盖所有状态变化）。

```mermaid
flowchart TD
  A["SPARSE RGB-D 与初始位姿"] --> B["CT1 实例语义 SLAM"]
  B --> C["单次地图与轨迹"]
  C --> D["CT2 跨会话关联及变化估计"]
  D --> E["持久 ID 的地图历史与事件"]
  E --> F["ST1 结合当前观测更新地图"]
  E --> G["ST2 结合部分当前图预测未见物体受体"]
  E --> H["ST3 结合当前图倒推事件"]
```

### 两类任务与评估边界

| 任务 | 方法输入与输出 | 评分 |
|---|---|---|
| CT1 | 单次 RGB-D → 轨迹及实例地图；mapping 模式给定轨迹 | 75 sessions；实例 F1@0.25/0.50、APE/RPE、失败数 |
| CT2 | 两次 map 或观测 → 对应 ID 与位姿变化 | 75 pairs；匹配 P/R/F1、增加/移除/移动准确率，motion@10/@20 |
| ST1 | 历史、当前事件、当前观测 → 当前地图（沿用历史 ID） | CT1/CT2指标 |
| ST2 | 历史、当前事件、部分当前图 → 已知未见对象的受体/容器或 absent | 变化对象受体准确率、变化检测 F1 |
| ST3 | 历史（可含过去事件）、当前完整图 → 当前两次间事件类型 | 事件集合 F1、精确集合匹配及 top-1 |

ST 共42对（18 ID真实时间，24 OOD用其他事件对的时间戳重配、地图和事件保持不变）；不是未见场所泛化。作者 ST1 使用给定 GT 轨迹的当前建图；所有 ST 用 GT 历史，ST2/3 当前部分/完整图也是真值，从而不混入历史构建错误。ST2 不要求预测真正从未在历史出现的新实例，ST3 除首项不评分顺序或重复次数。

### Preseasoned-SLAM 参考系统（CT1/2）

- CT1：YOLOE 分割、DeDoDe 关键点、DINOv3 与 SigLIP 2 外观特征；投影深度为点云。常速预测、PnP与实例关联、关键帧 BA、回环修正/地图合并。地图实例含2.5cm体素与地标，离线6Hz（每5帧），在线可跳帧及异步局部建图。
- CT2：从原始帧重建5mm实例云及 ViT-L crop/patch 特征，Tukey 鲁棒点到面 ICP 对齐；先局部重叠关联再全局外观关联，深度存在性检查否决不合理搬迁；RANSAC 与 ICP 多种运动假设，以重叠增益决策是否移动、外观与自由空间约束选位姿。对象移动判据平移≥10cm或旋转≥10°；motion@10要求对应正确且两种误差同时在阈值内。不能把该参考系统看作已使用事件的 ST 完整策略。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant D as SPARSE Capture
  participant S as run_semantic_slam.py
  participant M as prepare_sessions.py
  participant P as run_matching.py
  participant X as export_outputs.py
  participant E as 评估仓
  D->>S: RGB-D 帧和标定
  S->>S: SemanticSLAM.build/run/finish_session
  S->>M: map、检测、校正轨迹
  D->>M: 原始记录
  M->>P: 每次 session 的 NPZ 特征与密集云
  P->>P: PreparedSession、match_session_pair
  P->>X: A__B.json 与地图
  X->>E: CT2对应、点云及轨迹标准输出
  D->>E: build.py 另构建 scoring GT
  E->>E: validate.py、evaluate.py 输出 score 与逐单元 JSONL
```

固定版本实际源码路径见 [仓库核查](../../sources/repos/seasoned-place.md)。完整 scoring GT 单独供评估，不能混入待测输出；CT1 也有自身 export 入口。

## 评测与结果

| 作者报告指标 | 结果及条件 |
|---|---|
| CT1 SLAM offline F1@.25 / @.50 | 办公室0.638/0.406，会议室0.613/0.400；GT mapping 0.695/0.514 和0.660/0.531 |
| CT2 匹配 F1、全部变化 accuracy、motion@10 | 办公室0.668、51.0%、43.5%；会议室0.533、54.0%、33.6% |
| ST1 变化分类 | ID 33.5→62.3→62.3%；OOD29.4→46.8→59.5%，依次 history / +time / +time+events |
| ST2 LLM 变化对象受体正确率 | ID79.4→89.0→89.0%；OOD47.7→39.5→79.9%；GPT-6.1 Sol 每 pair/条件一次低 reasoning 调用 |
| ST3 事件集合 F1 | OOD 时间槽多数26.4%，LLM历史+time+历史事件87.4%，exact62.5%；不提供要推断的当前事件 |

## 与其他工作对比

CT1 扩展基线11/12列领先而非全面领先，办公室 APE 比 ORB-SLAM3 略差；LiDAR+IMU轨迹基线 Voxel-SLAM APE 1.56/1.00cm，非同传感输入且和参考真值存在同源条件。作者在线配置8 CPU核及 RTX A5000 一张；其他基线和 ORB-SLAM3共享资源。所有结果为作者报告，未独立复现。

## 工程实践

- **重定向就绪度**：手持传感记录和实例状态可直接用于相应的建图与空间记忆评测。机器人动作重定向还需要源动作轨迹、目标机器人映射和可执行性验证。
- 官方现已开放 [benchmark 评估](https://github.com/JeonghwaHeo/seasoned-place) 与 [Preseasoned-SLAM 参考代码](https://github.com/tentothepowerof3/preseasoned_slam)（均 MIT）、[HF 数据](https://huggingface.co/datasets/Y-Jang/seasoned-place)（CC BY-NC-SA 4.0）。论文未来时的发布描述已经更新。
- 小样本起步建议按参考仓下载两次 SPARSE 记录约3.6GB：完整数据卡约854GB、仅benchmark 仍443GB；Linux Python3.11 CUDA、SLAM README报告12–18GB显存、匹配≤5GB；DINOv3需申请权重访问，其他模型各自许可。评估仓建真值需要 NVIDIA Warp/GPU，评分可在CPU运行。
- 固定源码 ST2/ST3 metric 的4组本地断言通过，验证未答回退上一 visit 状态与事件集合计分；未完整运行训练/建图/GPU评价。数据卡与两份 manifest 已核对，未下载全量传感数据。
- 建议验收：先核对当前地点建图与ID一致性；再隔离 GT 历史评测“用历史”能力；最后用自身错误累积历史，量化性能退化，并在真实机器人长周期测试。不要把 receptacle 正确率直接换算为抓取成功率。

## 局限与风险

- 两个实际房间、活动脚本复演，缺跨家庭/开放域统计验证；不是连续活动视频，也没有真实自主机器人端到端操作验收。
- GT 位姿由 GLIM/ORB-SLAM3 等多传感优化估计，非动捕独立真值；留出 LiDAR point-to-map 残差约11–12mm，对微小误差不可过度解读。背面补全及不可见物体部分为生成/标注规则。
- 加入事件对 OOD 预测显著有益，是已给定活动上下文的条件结果；时间相关性的破坏是受控重配。ST3 仍只有62.5%完整事件集准确率，且不评价事件顺序。
- 数据非商业许可与代码 MIT 不等价；YOLOE/Ultralytics AGPL-3.0、DINOv3及其他权重组件独立条款。未经硬件验证不可将代码宣称为嵌入式8GB实时系统。

## 结论

**最重要的是分别验收“构建历史”和“用历史”，将时间规律与事件因果上下文分开。** 当前数据和参考代码可以支撑上述对照；自主闭环机器人的长期增益与真实取放仍待验证。

## 关联页面

- [ConceptGraphs](paper-conceptgraphs-open-vocabulary-3d-scene.md)：语义实例建图基线。
- [ORB-SLAM3](orb-slam3.md)：相机轨迹估计基线。
- [LT-Mem](paper-lt-mem.md)：多会话对象记忆及历史管理方向。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：将建图与时空推断的分项指标对应到感知和认知能力，再另行评测找物与取放。
- [机器人导航工作流](../methods/robot-navigation-workflow.md)：地图与定位模块。
- [视觉语言导航](../tasks/vision-language-navigation.md)：通过空间历史辅助搜索未见目标。

## 参考来源

- [论文全文核读归档](../../sources/papers/seasoned-place-arxiv-2612-41439.md)
- [项目主页核对](../../sources/sites/seasoned-place.md)
- [源码与测试核对](../../sources/repos/seasoned-place.md)
- [数据集版本和格式](../../sources/datasets/seasoned-place.md)

## 推荐继续阅读

- [原文 arXiv:2612.41439v1](https://arxiv.org/abs/2612.41439v1)
- [参考系统方法说明](https://seasoned-place.github.io/preseasoned-slam.html)
- [官方 benchmark 格式与协议](https://github.com/JeonghwaHeo/seasoned-place/blob/main/evaluation/README.md)

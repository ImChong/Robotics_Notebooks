---
type: entity
project_id: dexhoi
arxiv: "2611.39826"
project: https://dexhoi27.github.io/
dataset: https://huggingface.co/datasets/Leiyao-Cui/DexHOI
tags: [paper, dataset, dexterous-manipulation, human-object-interaction]
status: complete
updated: 2026-12-22
original:
  - ../../sources/papers/dexhoi-arxiv-2611-39826.md
  - ../../sources/sites/dexhoi-project.md
  - ../../sources/datasets/dexhoi.md
sources:
  - ../../sources/papers/dexhoi-arxiv-2611-39826.md
  - ../../sources/sites/dexhoi-project.md
  - ../../sources/datasets/dexhoi.md
related:
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/embodied-data-cleaning.md
  - paper-contactforge.md
  - paper-hiphi.md
  - ../methods/model-based-rl.md
  - ../methods/imitation-learning.md
summary: "400 Hz 八视角 RGB 人手—物体交互数据；以三维重建、物体动力学预测和仿真灵巧手跟踪验证高时间分辨率的价值。"
---

# DexHOI：高速人手—物体交互与灵巧操作数据集

## 一句话定义

用同步高速相机采集无手套的人手交互，以几何重建产生手与物体轨迹，再评估感知、短时物体动力学预测以及机器人仿真动作跟踪。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| HOI | Hand–Object Interaction | 手与物体之间的交互 |
| MHR | Momentum Human Rig | 人体/手部几何参数化 |
| MANO | Model with Articulated and Non-rigid defOrmations | 可变形手部参数模型 |
| IoU | Intersection over Union | 投影掩码与分割掩码的交并比 |
| MPJPE | Mean Per-Joint Position Error | 手部关节位置平均误差 |
| ATE | Absolute Translation Error | 物体轨迹绝对平移误差 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 论文 | DexHOI: A Dataset of High-Speed Hand-Object Interactions for Understanding and Learning Dexterous Manipulation（arXiv v1，2026-11-29） |
| 作者 | Leiyao Cui、Lifang Liang、Lecheng Ruan、Zihang Zhao |
| 机构 | 东阳光未来实验室（HEC Future Lab，论文署名） |
| 采集 | 8 台 RGB 相机（7 外部 + 1 第一视角），400 Hz，1920×1440 |
| 规模 | 16 人、30 个物体、17 项任务、272 条序列；10,553,992 张多视角 RGB 图像 |
| 原文 | [论文全文](https://arxiv.org/html/2611.39826v1) · [PDF](https://arxiv.org/pdf/2611.39826v1) · [项目页](https://dexhoi27.github.io/) · [数据集卡](https://huggingface.co/datasets/Leiyao-Cui/DexHOI) |

## 为什么重要

30 Hz 的通用视频数据可能错过高速手内旋转与接触切换。400 Hz 同步多视角图像为这类动态过程带来 2.5 ms 的采样间隔，但不意味着机器人执行控制也达到 400 Hz。多视角几何标签让动作研究不必只从像素反推运动；这与直接采集机器人电机动作的路线不同。

## 数据与标注

| 任务族 | 序列数 | 图像帧（官方项目页） |
| --- | ---: | ---: |
| 手内物体旋转 | 60 | 3,461,424 |
| 抛接 | 80 | 2,138,704 |
| 旋拧螺母 | 60 | 1,693,664 |
| 转笔 | 25 | 1,641,616 |
| 双球旋转 | 32 | 1,511,056 |
| 弹拨海绵块 | 15 | 107,528 |

逐帧提供手掩码、MHR/MANO 右手重建、物体 6D 位姿与配套相机标定；30 个带纹理的物体模型用于几何估计。接触模式分析由重建手物网格的穿透/邻近关系导出，属于计算标签，不是直接测得的触觉或力。论文报告手网格投影与分割掩码的中位 IoU 为 0.89，不等价于 3D 真值误差。

## 核心机制

- 外部相机用棋盘格及联合优化标定；头戴相机的 AprilTag 与手眼标定用于逐帧恢复运动相机外参。
- Sapiens2 分割并人工修正掩码后，使用 [SilHand](https://arxiv.org/abs/2611.16339) 做多视角 MHR 手部重建；同一参与者共享手型，再拟合出 MANO。
- CNOS 检测物体，FoundPose 初始化位姿，GoTrack 使用多视角几何优化；最后对手与物体轨迹做鲁棒时序精炼，处理遮挡、异常跳变和旋转对称歧义。
- 感知基准使用降采样至 30 Hz 的单路第一视角 RGB；动力学基准使用已知未来手轨迹预测物体运动；仿真学习用每条示范各自训练跟踪策略。这三组实验不共享同一个端到端策略。

## 流程总览

```mermaid
flowchart TD
    A["八视角同步 RGB"] --> B["相机标定与头戴相机逐帧位姿"]
    B --> C["手掩码与 SilHand 手部重建"]
    B --> D["检测、物体初始位姿及多视角精炼"]
    C --> E["手部时序优化及 MHR/MANO 参数"]
    D --> F["对称感知物体时序优化"]
    E --> G["同步几何数据集"]
    F --> G
    G --> H["第一视角手重建评测"]
    G --> I["手动作条件物体动力学预测"]
    G --> J["重定向后仿真技能跟踪"]
```

## 实验与评测

| 实验 | 数字 | 实验条件 |
| --- | --- | --- |
| 第一视角重建 | HaMeR MPJPE 28.46→11.08 mm；HaWoR 23.67→9.89 mm | 14 人训练、2 人留出；30 Hz RGB，参考为重建标注 |
| 物体运动预测 | 400 Hz 版本 ATE 13.93 mm，ARE 26.13°；15 Hz 版本 59.45 mm、99.32° | 转笔；同一跨人划分，固定 34 个预测步 |
| 相对变化预测 | 400 Hz RTE 0.75 mm、RRE 1.33°；15 Hz 为 36.12 mm、116.96° | 对相邻位姿差分；旋转考虑笔的轴向对称 |
| Wuji Hand 2 仿真 | 92.36% | 400 Hz 参考，不掉笔的参考持续时间占比 |
| Sharpa Wave W01 仿真 | 90.52% | 同一指标；MuJoCo Warp 物理仿真 2000 Hz、每参考序列各训练策略 |

34 步在 15 Hz 是约 2.27 秒，在 400 Hz 是 85 ms，因此预测误差不能解释为同一物理时间长度下仅靠频率提高的收益。跟踪时间占比也不是多个独立真机回合的成功率。论文没有给出该策略的实际机器人控制频率或真机验证。

## 对比与选型

与 [基于模型强化学习](../methods/model-based-rl.md) 的接触模型训练和 [模仿学习](../methods/imitation-learning.md) 的人类示范迁移相比，DexHOI 主要交付上游数据和三组可分开评估的基准。它不是为所有本体统一动作接口的数据集。

## 工程实践

数据卡列出的接口适合按帧读同步多视角输入。需要关注世界到相机与物体到世界变换方向、米制位姿与毫米制网格顶点差异，以及变动的第一视角外参。相关记录见[数据格式核查](../../sources/datasets/dexhoi.md)。

**源码运行时序图：不适用（未取得可运行文件）。** 数据卡说明有 Python 数据加载、可视化工具及 MHR_Hand 检查点，但文件访问受授权门槛限制。网页 3D 浏览器是预先发布的重建展示；不能用它假定训练、动态预测或机器人部署代码已公开，也未执行本地数据加载。

## 局限与风险

- **公开范围**：截至 2026-12-22，官方 HF 数据卡明确写有 25 条转笔序列待发布，需同意分享账号资料并接受条款才可下载仓库文件。未申请访问，未验证下载文件和完整发布覆盖；现有网页演示不代表可获取这些原始序列。
- 数据许可 CC BY-NC 4.0（非商业用途）；分列出的三个 Python 脚本和 MHR_Hand 检查点为 Apache-2.0，第三方网格与素材各有条款。论文 CC BY 4.0 不会自动放开数据商用。
- 八视角高频采集实际数据量很大；几何标签由模型估计而非独立 MoCap 真值，不宜把投影 IoU 当作几何精度证明。
- 机器人训练只对转笔单序列跟踪验证；两种模拟手的结果不证明跨任务统一策略或真机部署。

## 结论

DexHOI 的价值是高速、对齐且有几何标注的人手交互轨迹，而非现成机器人策略。

- 400 Hz 是相机采样率；区分采集频率、预测更新率和 2000 Hz 仿真物理步频。
- 比较动力学模型要固定物理时间窗口，不仅固定步数。
- 从人手轨迹到机器人动作需单独处理重定向、接触和本体差异。
- 转笔原始数据仍待发布，复现完整转笔实验前需补足数据与代码。

## 关联页面

- [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [具身数据清洗](../concepts/embodied-data-cleaning.md)
- [ContactForge：使用 DexHOI 的接触世界模型](paper-contactforge.md)
- [HiPHI：人手物交互采集对照](paper-hiphi.md)
- [基于模型强化学习](../methods/model-based-rl.md)
- [模仿学习](../methods/imitation-learning.md)
- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)

## 推荐继续阅读

- [DexHOI 原文 §3–5、§7–10](https://arxiv.org/html/2611.39826v1)：核对标注与实验口径。
- [官方任务浏览器](https://dexhoi27.github.io/#atlas)：查看 RGB 与交互式三维重建。
- [SilHand](https://arxiv.org/abs/2611.16339)：DexHOI 多视角手部重建组件。

## 参考来源

- [论文全文核查](../../sources/papers/dexhoi-arxiv-2611-39826.md)
- [项目网站核查](../../sources/sites/dexhoi-project.md)
- [数据集卡与许可](../../sources/datasets/dexhoi.md)

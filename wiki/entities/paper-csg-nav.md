---
type: entity
project_id: csg-nav
arxiv: "2611.11978"
project: https://xr-ui.github.io/CSGNav.github.io/
code: https://github.com/G-SEI-Lab/CSG-Nav
status: complete
updated: 2026-12-25
tags: [paper, robotics, navigation, object-goal-navigation, szu]
summary: "使用目标检测和视觉语义评分、距离高斯可靠度更新全局偏好地图、RGB-D几何验收到达的零样本导航方法。"
original:
  - ../../sources/papers/csg-nav-arxiv-2611-11978.md
sources:
  - ../../sources/papers/csg-nav-arxiv-2611-11978.md
  - ../../sources/repos/csg-nav.md
  - ../../sources/sites/csg-nav-project.md
related:
  - ../tasks/zero-shot-object-navigation.md
  - ../methods/robot-navigation-workflow.md
  - ../tasks/autonomous-exploration.md
  - ./paper-sa-2503-02247-wmnav-integrating-vision-language-models-into-wo.md
  - ./habitat-sim.md
---

# CSG-Nav：置信度感知语义几何融合零样本目标导航 / Confidence-Aware Semantic-Geometric Fusion for Robust Exploration and Accurate Zero-Shot Object-Goal Navigation

## 一句话定义

用互补语义线索选择探索方向，以距离衰减的置信度融合多视图偏好，再用目标匹配和 RGB-D 几何距离共同判断到达。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 场景描述、子任务及编号动作选择 |
| LLM | Large Language Model | 根据目标和多源证据评分 |
| RGB-D | Red Green Blue and Depth | 同步彩色与深度观测 |
| SR | Success Rate | 到达成功率 |
| SPL | Success weighted by Path Length | 路径长度加权成功率 |

## 为什么重要

检测到目标不等于到达目标；远处视角没有看见目标也不等于此方向没有目标。CSG-Nav 将两个错误分别约束在地图更新和停止判断中，不训练新的导航策略。

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Shoubin Chen、Rui Xu、Zehao Wu、Kai Zhang、Tao Huang、Zhou Liu、Qingquan Li |
| 机构 | 广东省人工智能与数字经济实验室（深圳）（Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ)）、深圳大学（Shenzhen University） |
| 版本 | arXiv:2611.11978v1（2026-11-09，35页）；Information Fusion 139 Part B，104937，2027-03；DOI [10.1016/j.inffus.2026.104937](https://doi.org/10.1016/j.inffus.2026.104937) |
| 预训练组件 | Qwen3-VL-4B、Qwen3-4B、YOLO-World |
| 开放状态 | 项目页、预印本、部分研究代码公开；未见完整可复现配置、独立主入口、实机部署代码或许可证文件 |

## 核心原理

### 第一层：语义源融合

论文每轮采六个相对方向（30、90、150、210、270、330°），RGB 组成全景给 VLM，YOLO-World 单图提取对象类别、框和置信度。LLM 从方向化的检测文本、场景描述、目标类别生成 0–10 分及解释：10 表示目标被认为已检测，否则按房间、通道、目标关联打0–9分。视觉语义分不等于经过标定的概率。

### 第二层：空间置信度融合

在 agent 位置 P 处定义 w(x)=exp(-||x-P||²/(2σ²))，用 RGB-D 与位姿构造可达方向掩码。对掩码内网格，偏好值 V'=(CV+wS)/(C+w)，可靠度 C'=(C²+w²)/(C+w)。初值 V=10、C=0.2，以乐观探索先验避免单次远距离低分抹掉潜在路径。σ是手工距离先验而非学习的观测方差；无掩码单元不更新。按方向掩码内均值选探索角，若某原始语义分为10则优先该方向。

### 第三层：语义几何决策

选角后生成语言子任务及是否看见目标的 flag；沿 WMNav 的 RGB-D 可达候选，以极坐标 (r,θ) 生成并筛除过短、碰撞风险及重复方向，将编号箭头投到 RGB 供 VLM 选取，接近目标时增密候选。论文在目标 flag 下选目标匹配且置信度≥0.25的最高置信框，反投影目标中心到世界坐标，最近三帧目标位置平均；语义匹配且距离<1.0m时 STOP，否则继续。欧氏接近不能替代路径可达性、碰撞安全或评测最短路径距离。

## 流程总览

```mermaid
flowchart TD
    A["目标类别与6方向RGB-D"] --> B["YOLO框、类别、置信度"]
    A --> C["VLM全景场景描述"]
    B --> D["LLM方向语义分与理由"]
    C --> D
    D --> E["距离高斯权重与可达掩码"]
    A --> E
    E --> F["历史偏好V和置信度C更新"]
    F --> G["选角与生成子任务及目标flag"]
    G --> H{"检测到目标？"}
    H -->|是| I["目标匹配与深度反投影"]
    I --> J{"满足距离条件？"}
    J -->|是| K["STOP"]
    J -->|否| L["RGB-D候选极坐标动作"]
    H -->|否| L
    L --> M["VLM选择编号箭头"]
    M --> N["执行与新观测"]
    N --> A
```

## 源码运行时序图

固定公开仓库 b2c8522 的 WMNavEnv/WMNavAgent **可见代码路径**（非论文完整配置）：

```mermaid
sequenceDiagram
    participant E as Env.run_experiment
    participant W as WMNavEnv._step_env
    participant S as SimWrapper
    participant A as WMNavAgent
    participant U as utils
    E->>W: 当前RGB-D、位姿
    loop 11次约30度旋转
        W->>S: step(PolarAction)
        S-->>W: RGB-D与位姿
        W->>A: navigability 更新方向掩码
    end
    W->>A: make_curiosity_value
    A-->>W: 全景评分和解释
    W->>A: update_curiosity_value
    W->>A: make_plan
    W->>S: 转至选定方向
    W->>A: step(obs)
    A->>A: _run_threads 预处理和历史距离检查
    opt 定位候选存在
        A->>U: YOLO匹配框、深度反投影
        U-->>A: 世界坐标
    end
    A-->>W: PolarAction 或 stop
    W-->>E: 动作与日志
    E->>S: step执行
```

源码 `make_curiosity_value` 在该类中仍将拼图直接给 PredictVLM，此路径未证实论文的 YOLO 文本与 VLM 描述再由 LLM 评分；`update_curiosity_value` 有真实高斯权重与两张图融合。停止检查使用已有目标位置列表的 XZ 平面均值距离（默认 1m），未见最近三帧裁剪或当帧匹配的硬门，同时预处理/停止并发早于本轮 YOLO 定位。公开实现与论文 Algorithm 1 应分开阅读。

## 实验与评测

Habitat 仿真：最多40导航步、行动0.5–1.7m、机体高0.88m半径0.18m、相机下倾约14°、FOV79°、480×640；停止时目标最短路径距离<1m为成功。

## 零样本导航基线与消融对比

| 数据 | CSG-Nav SR / SPL（%） | WMNav SR / SPL（%） |
|---|---:|---:|
| HM3Dv1（2000 validation episodes，20场景） | 58.9 / 24.5 | 58.1 / 31.2 |
| HM3Dv2（1000，36场景） | 71.6 / 29.5 | 69.8 / 27.8 |
| MP3D（2195，11场景） | 44.3 / 17.0 | 45.4 / 17.2 |

4B 为最大单个 VLM/LLM 模型的规模，非两模型总参数。HM3Dv1/v2 的 SR 在作者零样本比较中最高；训练型 PIRLNav HM3Dv1 SR64.1%，MP3D WMNav领先。

100个固定 HM3Dv2 episode（覆盖36场景、6类别；每配置仅跑一次）分阶段消融：空间 baseline69%、均匀67%、线性64%、高斯71%；固定高斯后语义 RGB/VLM71%、YOLO/LLM62%、RGB+YOLO/VLM72%、VLM描述+YOLO/LLM75%；固定全语义后纯语义停止75%、VLM几何74%、YOLO几何77%。不能把100回合的77%替代全验证集71.6%。σ 1–3m范围较稳定，0.5m较低；距离先验的可靠性样本只两物体、每距离五视角。

论文 Table 7 紧凑配置：VLM/LLM 1.64s、YOLO0.35s、空间融合0.82s、几何融合0.02s、导航更新/规划16.61s、峰值显存7.74GB；较大配置16.60GB、2.00s VLM/LLM。各项作者报告，不能视为 50Hz 低层控制或在8GB RTX3070必能运行。

## 真机验证

RGB-D轮式底盘、Jetson AGX Orin 64GB，作者报告本地推理。室外花园/公园 10/25（消防箱2、垃圾桶2、木椅1、电箱1、石椅4）；室内办公/走廊/活动房 15/25（电梯3、厕所1、饮水机5、乒乓桌3、健身器材3），每类5次。合计25/50（依据 Table 8 计算），不是仿真百分比。另举高位摄像头视野不足案例，不混入50次。未提供同平台匹配基线、控制环境扰动实验或逐次原始轨迹。

## 结论

CSG-Nav 的关键在于抑制不可靠语义证据与补充几何到达判断，适合研究低频导航决策而非端到端低层控制。

- 语义打分、空间可信度、停止触发应分别验收。
- 距离衰减保留对远处未知区域的探索机会，但不是学习或标定的置信度。
- 语义几何条件降低早停风险，但可能增加局部冗余运动、降低 SPL。
- 真实轮式测试只有50次、50%成功，不能外推跨底盘或复杂动态环境能力。
- 当前公开实现只有部分组件，不能用其直接复刻所有论文指标。

## 工程实践

先明确相机内外参、RGB/深度对齐及米单位；对象框 ROI 深度中值可能受背景影响，需记录观测时刻/目标 ID/路径可达性。源码 `utils.pick_best_bbox` 使用标签匹配和置信度，`estimate_goal_position_from_yolo_bbox` 读取 ROI 中值、中心像素并经相机位姿转换。代码中有硬编码路径与外部模型服务配置，README 的 Getting start 为空，`discrete_nav_controller.py` 空；无固定环境配置、权重或真机 SDK。仅静态阅读及 CPU 独立函数验证，不执行网络模型请求或机器人。

## 局限与风险

高度、遮挡、视角和相似对象识别仍会失败；手工初始化敏感，未证明距离高斯是概率置信度。论文版本与当前源码差异显著；出版版正文需授权，本文依据已通读的公开预印本。

## 关联页面

- [零样本目标导航](../tasks/zero-shot-object-navigation.md)
- [机器人导航工程流程](../methods/robot-navigation-workflow.md)
- [自主探索](../tasks/autonomous-exploration.md)
- [WMNav](./paper-sa-2503-02247-wmnav-integrating-vision-language-models-into-wo.md)
- [Habitat-Sim](./habitat-sim.md)
- [导航纵深](../../roadmap/depth-navigation.md)

## 参考来源

- [论文全文与出版记录](../../sources/papers/csg-nav-arxiv-2611-11978.md)
- [项目页](../../sources/sites/csg-nav-project.md)
- [固定源码归档](../../sources/repos/csg-nav.md)

## 推荐继续阅读

- [预印本全文](https://arxiv.org/pdf/2611.11978v1)
- [固定源码](https://github.com/G-SEI-Lab/CSG-Nav/tree/b2c8522a2ac483f5a7d1bde17ba5882b19bdebff)

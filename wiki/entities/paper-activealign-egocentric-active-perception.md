---
type: entity
tags:
  - paper
  - humanoid
status: complete
updated: 2026-12-12
arxiv: "2610.36859"
project_id: activealign-egocentric-active-perception
related:
  - ../overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
sources:
  - ../../sources/papers/last500-20261212-0092-paper-activealign-egocentric-active-perception.md
  - ../../sources/papers/activealign-egocentric-active-perception_arxiv_2610_36859.md
  - ../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md
summary: "ActiveAlign（主动感知）：ActiveAlign：通过主动感知对齐第一视角机器人操作（arXiv:2610.36859）：利用主动挥手动作和可微渲染完成手眼标定，再通过主动触碰及触觉反馈细化物体位姿；在 Unitree G1 上完成按钮和滑块等毫米级操作。"
original: ../../sources/papers/last500-20261212-0092-paper-activealign-egocentric-active-perception.md
---

# ActiveAlign（主动感知）：ActiveAlign：通过主动感知对齐第一视角机器人操作

**ActiveAlign（主动感知）**（*ActiveAlign: Aligning Egocentric Manipulation via Active Perception*，[arXiv:2610.36859](https://arxiv.org/abs/2610.36859)）收录于 senlanke「具身运控lab」10-26–10-30 前沿论文动态（人形/四足）。本页依据**周报条目 + arXiv 摘要页**整理，流程图依据论文方法部分（见参考来源），未逐页核对实验数字；指标与结论以论文为准。

## 一句话定义

**ActiveAlign（主动感知）：ActiveAlign：通过主动感知对齐第一视角机器人操作——利用主动挥手动作和可微渲染完成手眼标定，再通过主动触碰及触觉反馈细化物体位姿；在 Unitree G1 上完成按钮和滑块等毫米级操作。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 强化学习 |
| WBC | Whole-Body Control | 全身控制 |

## 为什么重要

- 周报所述待解决的问题：被动采集的图像难以准确恢复相机外参和物体位置，导致真实场景与仿真场景错位，影响毫米级操作。

## 流程总览

```mermaid
flowchart TD
    subgraph OFF["离线阶段"]
        A["多帧 RGB-D 重建场景与物体<br/>3DGS + BundleSDF"] --> B["GPT-6-Astra 经 Blender / MuJoCo<br/>生成仿真资产"]
        C["机器人 3DGS 模型 + LBS 形变 (DRRobot)<br/>用 MuJoCo 渲染采样相机参数与关节构型训练"]
    end
    subgraph ON["在线阶段 (实时)"]
        D["FoundationPose + GroundingDINO + SAM2<br/>把 RGB-D 观测映射为仿真模型"]
    end
    B --> D
    C --> W
    subgraph WAVE["ActiveAlign-Waving: 相机外参标定"]
        W["重要性采样: 假设相机朝向末端执行器"] --> X["挥手 / 取录制轨迹静止区间<br/>收集多个 (深度 Dk, 位姿 pk)"]
        X --> Y["可微渲染最小化深度损失 (式 2)<br/>初值取 URDF 相机位姿或 FoundationPose"]
    end
    D --> W
    Y --> Z["标定后的相机参数"]
    subgraph TOUCH["ActiveAlign-Touching: 触觉对齐"]
        T1["以待操作部件为兴趣点<br/>指尖缓慢下压至力超过阈值 Tforce"] --> T2["建立局部高度图 (action-to-height map)"]
        T2 --> T3["触觉修正后的运动基元<br/>用于按钮 / 滑杆毫米级操作"]
    end
    Z --> T1
```

图依据：论文 §2.1 Background / §2.2 Waving / §2.3 Touching / Fig.2-3 / 附录 A-B

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2610.36859](https://arxiv.org/abs/2610.36859) · [PDF](https://arxiv.org/pdf/2610.36859) |
| **作者（arXiv）** | Qiu, Ri-Zhao, Wen, Bowen, Jiang, Yifeng, Tessler, Chen, Heiden, Eric, Peng, Xue Bin, Wang, Xiaolong, Birchfield, Stan et al. |
| **机构（周报所述，未逐条核实）** | NVIDIA、加州大学圣迭戈分校 |
| **arXiv 评论栏** | （无） |
| **开源** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02） |
| **周报所述创新点** | 利用主动挥手动作和可微渲染完成手眼标定，再通过主动触碰及触觉反馈细化物体位姿；在 Unitree G1 上完成按钮和滑块等毫米级操作。 |

### arXiv 摘要节选（英文原文）

> Real-to-Sim-to-Real (Real2Sim2Real) enables structured world representations for planning, interpretability, and safe execution. Most existing approaches rely on passive perception, which creates real2sim gaps due to imperfect observation.

## 源码运行时序图

**不适用**：arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布），无可对齐的官方代码流程。

## 实验与评测

- 周报与摘要给出的数字/场景已写入上表「创新点」与摘要节选；其余实验细节、基线与成功率定义请回到论文正文。
- 读法：先对齐任务设定、传感器与成功定义（仿真/真机），再解读 headline 数字，勿跨论文直接比较。

## 与其他工作对比

| 维度 | 读法 |
|------|------|
| **同周对照** | 见 [人形/四足周报技术地图](../overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md)，按方向浏览同期论文 |
| **开源状态** | arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布） |

## 结论

**ActiveAlign（主动感知）：ActiveAlign：通过主动感知对齐第一视角机器人操作。**

1. 本页是入库级摘要，复现前请核对论文正文、附录与代码仓库。
2. 指标须连同实验条件解读。
3. 关注 arXiv 版本更新与代码发布。

## 工程实践：复核边界

仿真界面的相机姿态优化与真机带遮挡操作应分别评估。

## 局限与风险

仿真界面的相机姿态优化与真机带遮挡操作应分别评估。

## 关联页面

- [senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map](../overview/senlanke-weekly-2026-10-26-30-humanoid-quadruped-technology-map.md)
- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)

## 参考来源

- [一手原文核对](../../sources/papers/last500-20261212-0092-paper-activealign-egocentric-active-perception.md)：表 3 的 G1 留出视角 PSNR 为 33.13，Franka 为 27.63；不同机身在同图像指标上的结果不代表物理抓取成功率。

- [activealign-egocentric-active-perception_arxiv_2610_36859.md](../../sources/papers/activealign-egocentric-active-perception_arxiv_2610_36859.md)
- [wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md](../../sources/blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md)
- [arXiv:2610.36859](https://arxiv.org/abs/2610.36859)
- [arXiv PDF](https://arxiv.org/pdf/2610.36859)：已通读方法部分（实验与附录以略读为准）：§2.1 离线/在线 real2sim 流水线，§2.2 ActiveAlign-Waving，§2.3 ActiveAlign-Touching，§3 实验，附录 A-B

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2610.36859)

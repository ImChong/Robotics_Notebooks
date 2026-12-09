---
type: entity
title: "RevolveVLN: Evolving Egocentric Memory towards Spatial Intelligence in Vision-Language Navigation · 演化式自中心视觉语言导航记忆"
tags: [paper, vln, navigation, spatial-memory, streaming, casia, hkust, hkust-gz]
institutions: [casia, hkust, hkust-gz]
status: complete
updated: 2026-12-09
project_id: revolvevln
arxiv: "2611.35950"
project: https://yilinj10.github.io/RevolveVLN/
code: https://github.com/YilinJ10/RevolveVLN
summary: "RevolveVLN 从单目 RGB 流持续刷新导航历史，并把历史位姿与三维点转到当前相机坐标系，在 Qwen3-VL 的早期层融合几何后预测动作块。"
original:
  - ../../sources/papers/revolvevln-arxiv-2611-35950.md
sources:
  - ../../sources/papers/revolvevln-arxiv-2611-35950.md
  - ../../sources/sites/revolvevln.md
  - ../../sources/repos/revolvevln.md
related:
  - ../tasks/vision-language-navigation.md
  - ../methods/vla.md
  - ./paper-navgpt-3.md
  - ./paper-embodiedbrain.md
---

# RevolveVLN：随机器人视角变化的空间记忆

英文标题：RevolveVLN: Evolving Egocentric Memory towards Spatial Intelligence in Vision-Language Navigation

## 一句话定义

每次拿到新观测，不只往历史追加图像，还用积累的三维几何重新理解旧帧，并重新计算旧地点相对自己现在的方向和距离。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| VLN-CE | Vision-Language Navigation in Continuous Environments | 连续环境中的指令导航 |
| SR / OSR | Success Rate / Oracle Success Rate | 任务实际成功率 / 路径经过成功范围的比例 |
| SPL | Success weighted by Path Length | 成功率与路径效率的联合指标 |
| nDTW | normalized Dynamic Time Warping | 与参考路径的一致性 |

## 核心信息

Yilin Jia、Yangyi Zhong 等；中国科学院自动化研究所、香港科技大学（广州）、贝塔无限、香港科技大学。以 [arXiv v1](https://arxiv.org/abs/2611.35950v1) 正文及附录 A–D 为准；[贝塔无限项目页](https://betainfinityai.github.io/RevolveVLN/)附实机演示。

## 为什么重要

在[视觉语言导航](../tasks/vision-language-navigation.md)中，记住经过某扇门不等于知道它在当前位置的哪一侧。相比原样拼接历史图像，显式按当前视角重算历史位置，旨在减轻[视觉语言动作策略](../methods/vla.md)自己从跨视角图像推断相对方向的负担。

## 核心机制

| 模块 | 源信号与作用 |
|---|---|
| Refresh | 用选中的历史帧及当前帧视觉 token 作为查询，用本步 R³ 高层几何作键和值，对观测 token 做交叉注意力刷新。不是改写原始图像。 |
| Reinforce | 重用 Refresh 的当前帧注意力权重，融合三个中间层的几何特征，门控增强后残差注入 Qwen3-VL-4B 前三个解码层的当前视图。 |
| Relate | 在第 4 层把历史相机位姿与三维点转入当前相机坐标系，调制几何注意力的键和值，并只混合到有有效几何的当前帧 token。 |

模型推理时按回合保留 R³ 状态，收到每个新 RGB 观测即更新，包括动作执行期；规划只采当前帧和至多八帧均匀采样历史。训练则每个样本重置几何状态，按时间顺序读入选中帧，不跨样本共享几何状态。

## 流程总览

```mermaid
flowchart LR
  rgb["单目 RGB 观测流"] --> geometry["R³：流式几何特征、相机位姿和点"]
  rgb --> frames["当前 RGB 与最多八帧历史"]
  frames --> refresh["Refresh：更新选中视图"]
  geometry --> refresh
  refresh --> reinforce["Reinforce：对应关系复用；增强当前视图"]
  geometry --> relative["当前坐标系下的相对位姿与点"]
  reinforce --> relate["Relate：第 4 层融合相对几何注意力"]
  relative --> relate
  relate --> policy["Qwen3-VL：结合语言指令预测动作块"]
  policy --> motion["执行并获取新观测"]
  motion --> rgb
```

## 评测结果

| 论文设定 | R2R-CE SR / SPL | RxR-CE SR / nDTW | NavSpace 零样本宏平均 SR |
|---|---:|---:|---:|
| 仅基准专家示范 | 64.2 / 59.4 | 65.3 / 68.4 | 29.1% |
| 再加 110 万训练样本 | 69.3 / 61.3 | 70.0 / 72.9 | 33.7% |

表 1–2：R2R-CE/RxR-CE 为验证集未见场景结果。扩展版的 RxR-CE 成功率低于 LightNav-0 的 73.6%，但 nDTW 高 5.5 点；NavSpace 宏平均 SR 33.7% 高于 GPT-6.1-sol (high) 的 30.8%，精确移动分项却只有 12.9%，低于其 43.8%。表 3 中去掉 Reinforce，R2R-CE SR 从 64.22% 降到 42.79%；这是论文消融，不是独立复测。

## 与其他工作的对比

- **对比榜单基线：** 扩展训练后在 RxR-CE 的 SR（70.0%）低于 LightNav-0（73.6%），但路径一致性 nDTW 高 5.5 点；在 NavSpace 零样本宏平均 SR（33.7%）高于 GPT-6.1-sol (high)（30.8%），但精确移动分项（12.9% vs 43.8%）明显偏弱。
- **对比 [StreamVLN](./paper-rcl-2507-05240-streamvln-streaming-vision-and-language-navigati.md)、[EmbodiedBrain](./paper-embodiedbrain.md) 与 [NavGPT-3](./paper-navgpt-3.md)：** 相比直接拼接视频历史或采用俯视空间记忆/分层导航框架，RevolveVLN 通过 R³ 在当前相机坐标系下实时重算历史三维点与相对位姿，并在 Qwen3-VL 早期层融合几何。

## 结论

**RevolveVLN 验证了在单目 RGB 连续导航中按当前相机视角实时刷新历史三维几何，比单纯堆叠跨视角历史图像更能支撑空间推理，但精确距离与转角控制仍是明显短板。**

- 早期几何融合有效且不可或缺：消融显示去掉 Reinforce 会使 R2R-CE 成功率从 64.22% 骤降至 42.79%。
- 宏平均提升不代表细粒度控制达标：NavSpace 精确移动分项仅 12.9%，附录亦记录了明确距离/转角指令偏航的失败案例。
- 真机与仿真接口差异较大：仿真执行 4 步离散动作块，真机仍依赖远端 RTX 5090 D v2 推理与板载里程计/Hermite 曲线/Nav2 跟踪；策略训练、评测与权重目前均待发布。

## 工程实践

- 仿真配置预测最多 4 个离散动作，重规划前执行头 3 个；动作包含前进 0.25 m、左右转 15°及停止。真机是不同的执行接口：远端工作站推理，板载执行器按输入图像关联的里程计起始姿态积分，剔除已走过路段，以 Hermite 曲线连接当前位姿与剩余路点，由 Nav2 跟踪，纯旋转单独执行。
- 附录 D 的远端设备为单张 RTX 5090 D v2；报告最大观测模型进程显存为 15.79 GiB（1 Hz 采样），不是机载 GPU 要求或精确峰值保证。
- **源码运行时序图不适用：** [公开仓库和模型文件快照](../../sources/repos/revolvevln.md)可核查，但策略训练、评测、权重均待发布。流程图来自论文，不代表读取了策略实现或跑通复现。

## 局限与风险

六项零样本轮式室内任务是论文展示，未报告大样本真机成功率，也不能外推到人形。尽管策略观测是单目 RGB，实机低层路径执行仍用里程计。附录给出明确距离和转角指令偏航、靠近沙发后未恢复的失败例；NavSpace 的精确移动结果也反映这一边界。

## 关联页面

- [导航纵深路线](../../roadmap/depth-navigation.md)、[StreamVLN](./paper-rcl-2507-05240-streamvln-streaming-vision-and-language-navigati.md)：对照视频历史管理与几何重定位。
- [EmbodiedBrain](./paper-embodiedbrain.md)、[NavGPT-3](./paper-navgpt-3.md)：对照俯视空间记忆和分层导航执行。

## 参考来源

- [论文全文归档](../../sources/papers/revolvevln-arxiv-2611-35950.md)
- [官方项目页归档](../../sources/sites/revolvevln.md)
- [仓库与权重状态归档](../../sources/repos/revolvevln.md)

## 推荐继续阅读

- [arXiv v1 附录：训练、消融和真机部署](https://arxiv.org/html/2611.35950v1)
- [RevolveVLN 官方演示](https://betainfinityai.github.io/RevolveVLN/)

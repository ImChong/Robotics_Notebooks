---
type: entity
project_id: kinvas
arxiv: "2612.44926"
project: https://wrchen530.github.io/kinvas/
tags: [paper, wam, manipulation, geometry, camera-calibration, meta, tum]
status: complete
updated: 2027-01-01
summary: "Kinvas-WAM 将相机射线与URDF/FK机器人表面投影为像素对齐3D画布，联合生成视频、画布、动作并围绕夹爪裁剪；真实Franka五任务均值82%对RGB39.3%。"
sources:
  - ../../sources/papers/kinvas-arxiv-2612-44926.md
  - ../../sources/sites/kinvas-project.md
original:
  - ../../sources/papers/kinvas-arxiv-2612-44926.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../concepts/world-action-models.md
  - ../concepts/camera-calibration-zhang-nine-point-hand-eye.md
  - ./cosmos-3.md
  - ./droid-policy-learning.md
  - ./robolab.md
  - ./robotwin.md
---

# Kinvas：运动学画布约束的世界动作模型

[论文](https://arxiv.org/abs/2612.44926) · [项目](https://wrchen530.github.io/kinvas/)

## 一句话定义

把标定相机和机器人本体运动学转换成统一底座坐标系下的三通道像素画布，与观察和动作同模型去噪预测；不是估计整场景深度，而是显式编码已知机器人几何与观察射线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 联合未来视觉与动作预测 |
| FK | Forward Kinematics | 用关节位置得到连杆/夹爪位姿 |
| URDF | Unified Robot Description Format | 提供本体几何与运动学 |
| VAE | Variational Autoencoder | 共享冻结视频编码器 |
| CFG | Classifier-Free Guidance | 生成条件引导强度 |

## 为什么重要

RGB WAM 容易把机器人外观与动作的关系当数据相关性学习，视角改变后几何容易不一致。将相机几何、关节状态与机器人表面直接在像素空间对齐，让模型有明确空间线索，同时不用额外深度传感器。并非无需标定：DROID约半数因无法可靠恢复外参而未被纳入。

| 项目 | 内容 |
|---|---|
| 机构 | Meta Reality Labs Research、慕尼黑工业大学、Munich Center for Machine Learning |
| 基座 | Cosmos3-Nano |
| 数据 | DROID 34,198/65,609条（外相机 PointWorld 恢复）；RoboTwin单独训练 |
| 资源 | 截至2027-01-01 论文/项目页可读，代码标记 Code soon，未见独立权重 |

## 核心原理

```mermaid
flowchart TD
    K["相机内外参 底座坐标"] --> R["单位像素射线"]
    Q["机器人关节与URDF"] --> F["FK 夹爪表面栅格化"]
    F --> C["沿射线距离 机器人D 背景负偏置"]
    R --> C
    F --> D["静态相机夹爪中心裁剪与K修正"]
    D --> C
    C --> V["三通道 Kinvas 与RGB共享冻结VAE"]
    O["多视角RGB 状态 语言"] --> G["Cosmos3-Nano 联合Flow Matching"]
    V --> G
    G --> P["未来RGB 画布 动作"]
    P --> E["执行动作块并重新观察"]
```

以相机到基座 R,T、内参K计算单位射线d。相机画布 R d+T；取URDF/FK夹爪光栅化沿单位射线的距离D，表面P=D R d+T。统一每像素 C=z R d+T，机器人 z=D，背景 z=-0.4m（不是深度、不表示真实背景位置）；默认只渲染夹爪，减少整臂对背景射线遮挡。静态相机以夹爪投影为中心按0.7比例crop-resize，并用调整后的相机K'重新渲染，腕相机原样保留。附录 C.2 给出归一中心与 tanh 压缩 [0,1]，正文称 VAE 输入[-1,1]，缺源代码无法确认后续转换。

冻结 reasoner 与视频VAE，新增可学习模态嵌入，共用原始投影、位置、噪声步，RGB/画布/动作三路等权，未来对应RGB+画布一起0.3 token dropout。DROID共1当前+4未来帧（每8步），32×8动作；RoboTwin双臂32×14。训练32 H100约2天。未来画布是网络预测，不保证和FK逐帧硬约束一致，作者仅定性核对。

## 工程实践

尚未有公开可运行官方 Kinvas 实现，源码运行时序图不适用。独立验证可从标定单位与变换方向入手：使用同一夹爪表面点在不同已标定相机的计算结果应回到同一基座坐标；裁剪后K'要跟着像素缩放，背景负距离不要当环境深度。训练需要已知URDF、可靠外参和同步关节。部署真Franka三相机，15Hz关节阻抗控制，32步块执行16步后重规划；A100 BF16单次预测0.78秒（4步CFG1）对官方Cosmos3 3.06秒（4步CFG3、stride1且独立解码GPU），并非相同CFG/视频设定的受控速度对比。

## 实验与评测

| 仿真基准 | RGB-only | Kinvas-WAM | 条件 |
|---|---:|---:|---|
| RoboLab-120 | 27.7% | 44.5% | 120任务×10回合 |
| REALM | 56% | 68% | 10任务×10回合 |
| RoboTwin clean | 83.5% | 90.2% | clean训练 |
| RoboTwin random | 59% | 68.2% | clean训练，random未见 |
| RoboTwin random | 90.76% | 93.28% | clean+random训练 |

项目页指出RoboTwin RGB-only 数据增强及token dropout也有不同，不能完全归因画布。真实Franka零目标领域示范或微调，五任务匹配初态、盲评每策略27回合，按任务等权平均82% vs RGB-only39.3%、π0.5 40%、DreamZero34%；不能把等权均值直接乘27推总成功数。图8空间困难两任务每条件5次，不是全部真机设置。

随机相机在四项RoboLab任务上测试，默认Kinvas98.3/基线95%，随机88.8/65%；部分任务按早期结果选择，不当作120任务全量。消融condition only37.8%，predict only34.8%，两者44.5%（基线27.7%）；仅夹爪44.5%优于全臂41.5%。RGB/画布对齐定性展示不是物理安全保证。

## 结论

显式本体几何与观察射线能够补充RGB的空间对应。
- 区分标定先验、机器人表面与物体深度，背景射线不表示物体。
- 在改变相机位置时重新计算画布而不是仅调整图像像素。
- 先确认相机外参和关节同步；单做到像素对齐不证明控制安全。
- 报告同协议对比与额外视觉token、算力成本；真机证据局限于五任务。

## 与其他工作对比

RoboLab-120 的同数据 RGB-only 对照用于评估动作预测引入运动学画布的收益。RoboTwin 的 RGB-only 配置还涉及数据增强与 token dropout 差异，结果应按整套训练配置解读。与 π0.5、DreamZero 比较真机表现时，采用 Franka 五项任务的等权平均和匹配初态。

## 局限与风险

依赖已知机械臂和可靠相机标定，校准漂移、遮挡与异构本体尚需验证。语义误抓仍存在；额外画布使视觉token约加倍。公开代码及权重未见，实际运行性能与泛化未独立复现。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)、[机器人操作](../tasks/manipulation.md)、[WAM](../concepts/world-action-models.md)
- [相机及手眼标定](../concepts/camera-calibration-zhang-nine-point-hand-eye.md)
- [Cosmos 3](./cosmos-3.md)、[DROID](./droid-policy-learning.md)、[RoboLab](./robolab.md)、[RoboTwin](./robotwin.md)
- [WAM 纵深 Stage 3](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [Kinvas 全文](https://arxiv.org/html/2612.44926v1)
- [项目与评测数据](https://wrchen530.github.io/kinvas/)

## 参考来源

- [论文通读归档](../../sources/papers/kinvas-arxiv-2612-44926.md)
- [项目页归档](../../sources/sites/kinvas-project.md)

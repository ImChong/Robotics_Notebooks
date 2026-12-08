---
type: entity
status: complete
updated: 2026-12-08
project_id: ttt-drive
arxiv: "2612.04347"
project: https://aim-uofa.github.io/TTT-Drive/
code: https://github.com/aim-uofa/TTT-Drive
summary: "TTT-Drive 以同刻多相机融合和跨时刻快权重记忆组织动态高斯重建，避免整段视频的全局时空注意力。"
tags: [zju, monash, ntu, perception, real2sim]
original:
  - ../../sources/papers/ttt-drive-arxiv-2612-04347.md
sources:
  - ../../sources/papers/ttt-drive-arxiv-2612-04347.md
  - ../../sources/sites/ttt-drive.md
  - ../../sources/repos/ttt-drive.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-simulation-scene-generation.md
  - ../queries/robot-perception-stack-selection-loop.md
---

# TTT-Drive：以测试时场景记忆重建动态街景（Test-Time Scene Memory for Feed-Forward Dynamic Urban Reconstruction）

## 一句话定义

对同步车载多相机图像先在同一时刻融合，再更新本片段的快权重记忆，通过静态和运动高斯生成目标视图。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| TTT | Test-Time Training | 此处指在测试时用输入片段更新场景记忆快权重。 |
| 3DGS | 3D Gaussian Splatting | 用三维高斯表达并渲染场景。 |
| PSNR | Peak Signal-to-Noise Ratio | 目标视图重建的像素误差指标。 |
| LPIPS | Learned Perceptual Image Patch Similarity | 感知图像差异，越低越好。 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 论文 | arXiv:2612.04347v1，2026-12-02 |
| 作者 | Duochao Shi、Weijie Wang、Donny Y. Chen、Huanyi Zheng、Jia-Wang Bian、Bohan Zhuang、Hao Chen、Chunhua Shen |
| 机构 | 浙江大学 CAD&CG 国家重点实验室、莫纳什大学、南洋理工大学 |
| 产物 | 论文、项目演示与官方占位仓；核查日未释放可运行实现或检查点。 |

## 为什么重要

直接对长片段全部相机 token 做全局注意力，输入越长，代价越难控；只用局部窗口又容易忘掉早先几何。TTT-Drive 把同刻多视角互证与跨刻记忆更新分离，为动态城市场景回放、多相机重建给出不同的计算折中。

## 核心原理与方法

同一时刻的同步标定图像经切分和空间交互后一起更新快权重，跨时刻积累场景信息；源视图查询适配后的记忆，解码与源观察对应的高斯。动态物体按对象运动线索传播至目标时刻，静态成分保持，训练时加强动态区域监督并用相机感知的时序约束抑制拖影。快权重不是持久地图数据库，也不是针对每一场景反复做光度优化。全文使用完整输入扫描，不能仅凭「时序更新」就把论文结果当作无未来帧的流式在线重建。

```mermaid
flowchart LR
  A["同步标定的多相机图像"] --> B["同一时刻的跨视角交互"]
  B --> C["跨时刻更新 TTT 快权重"]
  C --> D["源视角查询并解码高斯"]
  D --> E["静态场景高斯"]
  D --> F["动态实例高斯"]
  G["真值或外部估计的物体运动线索"] --> H["动态高斯向目标时刻传播"]
  F --> H
  H --> I["合成目标时刻的新视角"]
  E --> I
```

## 源码运行时序图

**不适用**：截至 2026-12-07，作者仓库只有 README、许可证和展示资产，训练/推理代码及检查点均为待发布；上图仅描述论文机制，不冒充已核实的源码调用。

## 工程实践

把输入范围、相机轨迹和物体运动信号的来源一同记录。最终估计分支用 YOLO11x 框与双向 RAFT 对应，结合重建点和已标定相机反投影求实例的三维平移；光流本身并不输出三维速度。GT Cues 使用数据集对象标注；Estimated Cues 由外部模块利用源观察计算，不等于无外部依赖。论证延迟时必须分别实测同步及预处理、运动估计、场景记忆、解码与渲染，不能把神经网络前向延迟当成闭环驾驶时延。附录表 B 在 8 秒、48 源视角协议下报告 GT Cues 每输出视角 20.6 ms，包含线索构建的 RAFT Estimated Cues 为 37.9 ms，DGGT 为 120.7 ms（其离线天空掩膜不计入）。

## 评测与对比

- nuScenes 标准训练与验证划分 700/150 段；主协议从 3 台前视相机每 0.5 秒取一次源帧，2/4/8/16 秒对应 12/24/48/96 源图像。拉长窗口同时扩大重建范围；固定 16 秒再加密视角，是另一项消融。
- nuScenes 16 秒动态区域，在 Estimated Cues 下为 18.77 dB PSNR、0.322 LPIPS，DGGT 为 16.68 dB、0.419；GT Cues 为 20.30 dB、0.251。不要混用两类输入。
- Waymo 与 Argoverse 2 使用 nuScenes 训练模型，在目标数据集不微调，按 2 秒协议测试；这不是跨城闭环控制实验。小目标、遮挡和对象定位误差仍可造成边缘模糊与背景混合。

## 局限与风险

长序列可扩展性是在作者所用数据、分辨率与硬件下比较，不能直接等同实时驾驶时延。高斯渲染指标不能验证可碰撞性、交通行为或闭环决策；官方发布仓尚无可运行源码。

## 结论

对固定相机配置，场景记忆构建随时间步线性增长；动态线索质量仍限制最终重建。

- 用 2–16 秒规范测不同重建范围，并另做固定范围加密视角对照。
- 将动态与整帧指标分别汇报，避免静态背景掩盖运动误差。
- 复现时区分标注条件与实际估计条件，纳入外部模块耗时和失效统计。
- 若目标是实时部署，另测因果前缀和逐帧时延；渲染质量不能替代交互或驾驶验收。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)：同刻多视图提供几何信息，跨刻记忆处理长上下文。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：可作为几何和外观资产入口，碰撞和动力学仍需另行验收。
- [机器人视觉感知栈选型闭环](../queries/robot-perception-stack-selection-loop.md)：归入第三层多相机动态三维重建与外部运动线索消费，区分视觉渲染指标与下游可碰撞/闭环驾驶输入。

## 推荐继续阅读

- [作者项目页与定性视频](https://aim-uofa.github.io/TTT-Drive/)；数据协议优先对照[论文 v1 第 4 节](https://arxiv.org/html/2612.04347v1)。

## 参考来源

- [论文 v1 归档](../../sources/papers/ttt-drive-arxiv-2612-04347.md)
- [官方项目页归档](../../sources/sites/ttt-drive.md)
- [官方仓库发布状态](../../sources/repos/ttt-drive.md)

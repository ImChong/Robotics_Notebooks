---
type: entity
project_id: silhand
arxiv: "2611.16339"
project: https://silhand26.github.io/
code: https://github.com/leiyaocui/SilHand
weights: https://github.com/leiyaocui/SilHand/blob/main/pretrained_weight/silhand.pth
dataset: https://huggingface.co/datasets/Leiyao-Cui/SilHand
tags: [paper, hand-pose-estimation, dexterous-manipulation, synthetic-data, sim2real]
status: complete
updated: 2026-12-22
original:
  - ../../sources/papers/silhand-arxiv-2611-16339.md
  - ../../sources/sites/silhand-project.md
  - ../../sources/repos/silhand.md
  - ../../sources/datasets/silhand.md
sources:
  - ../../sources/papers/silhand-arxiv-2611-16339.md
  - ../../sources/sites/silhand-project.md
  - ../../sources/repos/silhand.md
  - ../../sources/datasets/silhand.md
related:
  - ../concepts/mano.md
  - ../concepts/motion-data-quality.md
  - ../concepts/motion-retargeting.md
  - ../methods/wilor.md
  - ../tasks/manipulation.md
summary: "以已标定多视角二值人手掩码代替 RGB 纹理，使用合成几何训练手部全局位姿、关节状态与形状重建器；区分参考几何渲染掩码的 Clean 指标和真实图像分割后的重建效果。"
---

# SilHand：由多视角二值掩码进行人手三维重建 | Hand in Silhouette

## 一句话定义

输入同步且相机已标定的**人手二值掩码**，通过公制 3D 网格采样融合多视角投影证据，恢复世界坐标系手腕变换、手部姿态与形状；从几何而非真实感 RGB 训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| MPVPE | Mean Per-Vertex Position Error | 平均顶点位置误差 |
| MPJPE | Mean Per-Joint Position Error | 平均关节位置误差 |
| RR | Root Relative | 去除手腕平移后计算误差 |
| PA | Procrustes Alignment | 去除相似变换后计算误差 |
| ROI | Region of Interest | 感兴趣区域 |
| IoU | Intersection over Union | 掩码交并比 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 论文 | Hand in Silhouette: Synthetic-to-Real Multi-View Hand Reconstruction via Binary Masks，2026-11-12 arXiv v1 |
| 作者 | Leiyao Cui、Lecheng Ruan、Zihang Zhao |
| 机构 | 东阳光未来实验室（Future Lab, HEC Group / HEC Future Lab） |
| 项目主页 | [SilHand](https://silhand26.github.io/) |
| 代码与权重 | [官方仓库](https://github.com/leiyaocui/SilHand)；右手推理 checkpoint 9.3 MB |
| 数据 | [Hugging Face](https://huggingface.co/datasets/Leiyao-Cui/SilHand)；合成几何与五个预处理真实数据集 |
| 开放边界 | 推理/评估实现已发布，不含完整训练入口；MANO v1.2 需要另行遵循许可下载，未确认仓库独立软件许可 |

## 为什么重要

真实手部动作难以得到大规模准确三维真值，而合成 RGB 的外观差异也会降低迁移效果。丢弃纹理能统一合成与真实观察接口，但不会消除遮挡、标定和分割误差；特别适合把手部几何估计作为灵巧操作数据管线的上游。

## 核心机制

- 从合成自由手姿态和 Dexonomy 抓握样本构建几何监督，分别检查解剖活动范围、自碰撞和手物碰撞。60,000 + 46,775 = 106,775 个合成训练实例，随机相机参数和全局手位姿，渲染掩码并扰动可见性、边界、前臂和视角；不更改目标三维几何。
- 每个视角的 mask 与 Plücker 射线独立编码。相机射线估计中心，再用公制 16×16×16 网格（边长 0.25 m），投影到各相机上双线性采样特征。跨视角注意力联合 mask/ray 线索，3D CNN 得到共享体素特征。
- 从体素预测世界系关节，借助手掌六点确定刚体旋转，腕部位置提供平移。再将空间坐标转换到去除全局刚体变换的手腕规范系。
- 规范系的姿态查询 token 和形状 token 从体素读取信息。输出解剖参数以及静息顶点，后者经 MANO 形状空间投影为十维系数。不会直接生成目标机器人手的关节控制量。
- 训练约 2.31M 参数，单张 RTX 5090、AdamW、1,000,000 steps、batch 32；没有在真实手部样本微调。训练依然使用真实数据集的相机参数及经验形状分布作为几何先验。

## 流程总览

```mermaid
flowchart TD
  A["合成手形与抓握几何"] --> B["随机相机与遮挡渲染"]
  B --> C["二值掩码与已知相机参数"]
  R["真实 RGB 的人手分割"] --> C
  C --> D["掩码编码与 Plucker 射线"]
  D --> E["公制 3D 网格投影采样"]
  E --> F["跨视角注意力与 3D CNN"]
  F --> G["世界系关键点与手腕变换"]
  F --> H["规范化体素表示"]
  G --> H
  H --> I["解剖姿态与 MANO 形状"]
  I --> J["世界系手网格和关节"]
  G --> J
```

## 输入输出与源码运行时序图

开源实现的模型输入字典按字段组织，并非单一平铺动作向量。

| 字段 | 形状或索引 | 意义 |
| --- | --- | --- |
| masks | B×V×224×224 | 已裁切的前景 mask；无 RGB 纹理 |
| cam_extrinsics | B×V×4×4 | world-to-camera，数据文件 camera_params 的 0–15 |
| cam_intrinsics | B×V×3×3 | 内参，数据文件 camera_params 的 16–24；裁切时同步修正 |
| valid_views | B×V | 视角有效位；默认配置 V=8，缺失/空视角被屏蔽 |
| pose_params | B×21 | AMANO 解剖关节表示：拇指 0–4，其余四指分组 5–8、9–12、13–16、17–20 |
| shape_params | B×10 | MANO 形状系数 |
| global_pose | B×4×4 | 手腕到世界的刚体变换 |
| vertices_world / joints_world | B×778×3 / B×21×3 | 由 AMANO 解码得到，长度单位 m |

数据集的 43 维 AMANO 参数是 21 姿态 + 10 形状 + 12 腕部变换；不能把这个存储向量与运行时 4×4 变换混为一谈。姿态的确切关节次序见 [amano_right.yaml](https://github.com/leiyaocui/SilHand/blob/main/config/hand_model/amano_right.yaml)（参数名为 thumb1_rx、thumb1_ry、thumb1_rz、thumb2_rz、thumb3_rz，其后每指近节 ry/rz、中节 rz、远节 rz）。

```mermaid
sequenceDiagram
  participant I as infer.py
  participant D as AMANOObjectDatamodule
  participant M as SilHand.forward
  participant A as AMANO
  participant E as benchmark_metrics
  I->>I: load_model and strict checkpoint loading
  I->>D: test_dataloader
  I->>D: postprocess batch
  D->>D: render_observations with DRTK and object depth
  D->>D: prepare_model_inputs and crop intrinsics
  D-->>I: masks calibration and valid_views
  I->>M: predict_model_inputs
  M->>M: camera_geometry then point_lifter
  M->>M: world_volume_encoder and palm pose estimator
  M->>M: canonical_decoder then pose and shape heads
  M-->>I: pose_params shape_params global_pose
  I->>A: decode world geometry
  A-->>I: world vertices and joint frames
  I->>E: compare predicted and reference geometry
  E-->>I: six errors in mm
  I->>I: metrics.csv and metrics.json
```

以上是官方公开 Clean 评测入口的静态调用路径；模型本体可接外部二值 mask，但公开 CLI 默认从标注几何渲染掩码，不能误解为在线原始视频入口。

## 关键结果与评测

论文 §4.2 表 1：输入为由参考几何渲染并保留物体遮挡的 Clean 掩码；RGB 基线仍使用真实 RGB 图像，因此这个协议消除了输入与标注不一致，但不是相同真实观测的公平性完全对齐。

| 数据集 | 最佳 RGB 基线 MPVPE（mm） | SilHand MPVPE（mm） | SilHand MPJPE（mm） |
| --- | ---: | ---: | ---: |
| DexYCB-MV | 5.45 | 2.07 | 2.12 |
| HO3D-MV | 7.63 | 2.79 | 2.76 |
| OakInk-MV | 5.94 | 2.95 | 3.00 |
| ARCTIC-MV | 5.89 | 2.99 | 3.00 |
| InterHand-MV | 7.64 | 3.52 | 3.59 |

49.2–63.4% 是 MPVPE 相对降低幅度，不是抓取成功率，更不是使用未经验证真实掩码的精度。C4 受控掩码腐蚀相对 Clean 的误差最大增加 1.63 mm；C3 与 SAM3 合成测试上的 IoU / 边界 F1 最接近，不等于所有真实分割错误都能被覆盖。

真实图像产生的 SAM3 掩码另有观测一致性协议（表 2、附录 A.6）：ARCTIC/InterHand 使用 8 个输入视角并留出 1 个评估视角。在 15,565 / 19,758 个非空的留出视角样本中，排除可见物体像素后中位 IoU 为 81.9 / 83.1%，基线 POEMv2 为 79.0 / 81.8%，原始标注为 80.1 / 83.9%。PALM 真实扫描的表 10，网格到扫描表面距离为 3.109 mm（POEMv2 3.498 mm），IoU 83.1%（80.6%）。

附录消融表 9 的五套平均 MPVPE / PA-V，完整 Clean 为 2.86 / 1.92 mm；直接回归整体位姿为 3.39 / 2.60，无规范化为 3.18 / 2.24，均值池化为 3.01 / 2.06。保留几何分解是有实证价值的。

## 与其他工作对比

[WiLoR](../methods/wilor.md) 从视觉检测与手部参数恢复出发，SilHand 则依赖多视角掩码及已知相机；前者更适合单视角输入选择，后者利用多个已标定相机的共同几何约束。本工作只是 [操作任务](../tasks/manipulation.md) 的参考手部数据上游，不直接学习机器人策略。

## 工程实践

- 数据集发布了 115,283 个真实测试样本；11.87 GB 数据包也包含原始训练/验证划分，并非 SilHand 使用这些真实样本训练。按 split 索引访问几何行，按 split 位置访问视角掩码。
- 官方推理依赖 CUDA/DRTK 与单独许可的 MANO 资产；默认 BF16 mixed、编译模型、batch 32。没有确认 RTX 3070 上的速度或显存。不能从 checkpoint 大小推断完整显存。
- 实际捕捉评估应记录相机内外参、同步、mask 质量、遮挡及留出视角一致性；重定向到灵巧手前需验证动作时序、机器人关节限位和接触，而不是把 MANO/AMANO 参数直接写入机器人控制器。

## 局限与风险

- 遮挡导致不同姿态可能有近乎相同的 silhouette。附录 A.7 中几乎相同掩码的小幅指节扰动，其指尖位移相对误差 29.70%，可区分的较大扰动为 7.18%；两组扰动幅度不同，不能当纯 mask IoU 因果消融。
- 相机内外参误差会使投影证据错位；附录 A.9 的 L4 联合扰动使 ARCTIC MPVPE 2.99→8.05 mm，更多视角也不意味着任意布置都有效。
- 公开权重仅右手，未确认训练代码、许可、直接真实 RGB 的部署 CLI 或真机机器人闭环；本次仅静态核对论文、项目、数据说明及公开源码，未运行基准。

## 结论

几何优先的掩码接口是一种可复用的合成到真实人手重建路线，尤其适合作为人类演示数据的上游标注。

- Clean 数字、真实分割结果与机器人操作表现应分开。
- 相机几何与 mask 一致性是进入下游的前提。
- 现有发布可核对右手重建推理、权重与测试集；训练和跨本体重定向不在当前实现范围。
- 先完成手部数据质量验收，再接灵巧手动作映射。

## 关联页面

- [MANO](../concepts/mano.md)
- [动作重定向](../concepts/motion-retargeting.md)
- [Motion Data Quality](../concepts/motion-data-quality.md)
- [WiLoR](../methods/wilor.md)
- [Manipulation](../tasks/manipulation.md)
- [动作重定向纵深路线](../../roadmap/depth-motion-retargeting.md)

## 推荐继续阅读

- [论文 §3、§4、附录 A](https://arxiv.org/html/2611.16339v1)
- [官方推理源码](https://github.com/leiyaocui/SilHand/blob/main/infer.py)
- [公开数据格式与划分](https://huggingface.co/datasets/Leiyao-Cui/SilHand)

## 参考来源

- [论文全文核对](../../sources/papers/silhand-arxiv-2611-16339.md)
- [项目页](../../sources/sites/silhand-project.md)
- [仓库和推理流程核对](../../sources/repos/silhand.md)
- [数据集格式](../../sources/datasets/silhand.md)

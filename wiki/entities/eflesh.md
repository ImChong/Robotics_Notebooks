---
type: entity
tags: [paper, repo, tactile-sensing, magnetic-tactile, visuo-tactile, manipulation, nyu]
status: complete
updated: 2026-12-12
project_id: eflesh
arxiv: "2506.09994"
code: https://github.com/notvenky/eFlesh
project: https://e-flesh.com/
summary: "eFlesh 是由可打印微结构、嵌入磁体和磁力计构成的低成本触觉皮肤，可学习估计接触位置、法向/剪切力与滑移。"
related:
  - ../concepts/tactile-sensing.md
  - ../concepts/visuo-tactile-fusion.md
  - ./paper-vtap-gripper.md
  - ./paper-taco-tactile-sensor-benchmark.md
original:
  - ../../sources/papers/next500-inbound-health-20261212-142.md
sources:
  - ../../sources/papers/next500-inbound-health-20261212-142.md
  - ../../sources/papers/eflesh_arxiv_2506_09994.md
  - ../../sources/repos/eflesh.md
  - ../../sources/sites/eflesh-project.md
---

# eFlesh：可定制磁性触觉皮肤

[eFlesh](https://e-flesh.com/)（NYU；[论文](https://arxiv.org/abs/2506.09994)，[代码](https://github.com/notvenky/eFlesh)）是一种低成本软触觉传感器：将磁体嵌入柔性 TPU 微结构，外力造成磁体相对磁力计位移，学习模型再从磁信号估计接触位置、力与滑移。参数化微结构使传感器既能适配不同外形，也能调节机械顺应性和传感响应。

## 一句话定义

> eFlesh = 可打印 TPU 微结构中的磁体发生形变，由磁力计读数和学习模型估计接触位置、力与滑移。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| TPU | Thermoplastic Polyurethane | 构成柔性触觉皮肤的可打印弹性材料 |
| CAD | Computer-Aided Design | 用于设计参数化微结构的计算机辅助设计 |
| STL | Stereolithography | 常见三维网格文件格式，CAD-to-eFlesh 可作为输入 |
| OBJ | Wavefront OBJ | 常见三维网格文件格式，也可用于生成传感器结构 |
| USB | Universal Serial Bus | 论文中的精细操作任务之一 |
| NYU | New York University | 论文团队所属机构缩写 |

## 系统链路

```mermaid
flowchart LR
  A[外力接触] --> B[TPU 微结构形变]
  B --> C[磁体相对位移]
  C --> D[磁力计读数]
  D --> E[学习式接触 / 力 / 滑移估计]
  F[可调 CAD 微结构] --> B
```

## 关键结果与边界

项目页报告接触定位误差约 **0.5 mm**、法向力预测误差 **0.27 N**、剪切力预测误差 **0.12 N**，并在未见物体上取得约 **95%** 滑移检测表现。论文涉及插 USB、插头、刷卡和白板擦拭等精细操作。视触觉任务成功率网页和论文摘要分别呈现约 90% 与 91% 的平均值，属于表述/版本的轻微差异，应按来源口径引用；这些都是论文实验条件下的结果。

## 制造与复现

基本硬件由家用 3D 打印的 TPU 结构、嵌入式永磁体和磁力计板组成。CAD-to-eFlesh 工具从凸形 OBJ/STL 生成传感器结构；仓库还提供微结构生成、标定/数据及滑移与操作实验代码。克隆时需递归获取子模块并检查每个依赖、模型及数据的许可；低成本硬件不代表免标定或跨装置零样本通用。

## 源码运行时序图

以下时序图基于仓库 `README.md` 与 `characterization/train.py` 梳理，展示从微结构生成、磁力计串口采集到空间定位（`SensorSpatialDataset`）及法向/剪切力（`SensorForceDataset`）`MLP` 标定训练的完整源码执行流程。

```mermaid
sequenceDiagram
  autonumber
  participant Micro as microstructure_inflators / Notebooks
  participant MCU as qtPy (5X_eflesh_stream.ino)
  participant CLI as characterization/train.py (main)
  participant DS as SensorSpatialDataset / SensorForceDataset
  participant Fit as fit() + MLP(hidden=128)
  Micro->>Micro: build.sh 编译后运行 regular.ipynb / cut-cell.ipynb 生成带磁体腔 STL
  MCU-->>CLI: 5X_eflesh_stream.ino 采集磁力计数据并整理为 sensor_post_baselines.csv 与 states.csv
  CLI->>CLI: 解析 --mode (spatial / normal / shear) 与 --folder
  alt --mode spatial (三维接触位置)
    CLI->>DS: SensorSpatialDataset(states_csv, sensor_csv, z_thresh)
    DS-->>CLI: 最近时间戳对齐 sensor_time 与 states_xyz 并按 z_thresh 过滤
  else --mode normal / shear (单轴力)
    CLI->>DS: SensorForceDataset(states_csv, sensor_csv, target_col)
    DS-->>CLI: 过滤 target_col != -1 并按最近时间戳对齐
  end
  CLI->>Fit: fit(dataset_full, out_dim, epochs, batch_size, lr)
  Fit->>DS: 按 80/20 划分 train_idx / val_idx 并仅用训练集均值方差标准化
  loop epochs 轮训练与验证
    Fit->>Fit: train_loader 前向 MLP + nn.MSELoss + optim.Adam 更新
    Fit->>DS: val_loader 推理后调用 unnormalize_y() 计算物理单位 RMSE
  end
```

## 参考来源

- [固定版原文核对](../../sources/papers/next500-inbound-health-20261212-142.md)

- [eFlesh 论文归档](../../sources/papers/eflesh_arxiv_2506_09994.md)
- [eFlesh 官方仓库归档](../../sources/repos/eflesh.md)
- [eFlesh 官方项目页归档](../../sources/sites/eflesh-project.md)
- [论文](https://arxiv.org/abs/2506.09994)、[官方仓库](https://github.com/notvenky/eFlesh)、[项目页](https://e-flesh.com/)

## 为什么重要

在相同材料结构、安装和任务下比较模态。

## 核心原理

表 1 的成功统计按三个评测批次、每批十次 rollout 汇总，且分开报告视觉及磁触觉输入。

## 工程实践

在相同材料结构、安装和任务下比较模态。

## 局限与风险

单任务策略结果不证明任意几何或工况的传感性能。

### 原文核对：证据与适用边界

表 1 的成功统计按三个评测批次、每批十次 rollout 汇总，且分开报告视觉及磁触觉输入。

单任务策略结果不证明任意几何或工况的传感性能。

## 关联

- [Manipulation](../tasks/manipulation.md) — 接触位置、力与滑移估计可服务抓取操作，但需逐任务验证传感与控制效果。
- [Tactile Impedance Control（基于触觉反馈的阻抗控制）](../methods/tactile-impedance-control.md) — 将触觉估计接入刚度/阻尼调节前，需另行标定力映射并设计反馈环。

- [触觉感知](../concepts/tactile-sensing.md)：磁性形变传感与力/滑移估计。
- [视触觉融合](../concepts/visuo-tactile-fusion.md)：触觉闭环如何补足视觉遮挡。
- 来源：[论文](../../sources/papers/eflesh_arxiv_2506_09994.md)、[仓库](../../sources/repos/eflesh.md)、[项目页](../../sources/sites/eflesh-project.md)。


## 关联页面

- [关联条目](../concepts/tactile-sensing.md)
- [关联条目](../concepts/visuo-tactile-fusion.md)
- [关联条目](./paper-vtap-gripper.md)

## 推荐继续阅读

- [固定版论文原文](https://arxiv.org/pdf/2506.09994v1)

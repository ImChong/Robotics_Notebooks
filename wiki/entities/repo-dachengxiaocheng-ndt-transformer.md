---
type: entity
status: complete
project_id: repo-dachengxiaocheng-ndt-transformer
updated: '2026-12-10'
tags:
- repo
- github
summary: dachengxiaocheng/NDT-Transformer 的独立仓库级详情；ICRA 2021 基于正态分布变换（NDT）与 Transformer+NetVLAD 的大规模 3D 点云重定位 PyTorch 实现。
code: https://github.com/dachengxiaocheng/NDT-Transformer
repository_owner: dachengxiaocheng
original:
- ../../sources/repos/repo-dachengxiaocheng-ndt-transformer.md
sources:
- ../../sources/repos/repo-dachengxiaocheng-ndt-transformer.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# NDT-Transformer 仓库详情 | dachengxiaocheng/NDT-Transformer

## 一句话定义

`dachengxiaocheng/NDT-Transformer` 是 ICRA 2021 论文 *NDT-Transformer: Large-Scale 3D Point Cloud Localisation using the Normal Distribution Transform Representation* 的官方 PyTorch 实现，直接以正态分布变换（NDT）单元及其协方差统计量作为 Transformer 编码器与 NetVLAD 聚合层的输入来完成大规模点云地点识别。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| NDT | Normal Distribution Transform | 正态分布变换，将原始点云压缩为带均值与 3x3 协方差的局部高斯单元 |
| VLAD | Vector of Locally Aggregated Descriptors | 局部聚合描述符向量，代码中由 `NetVLADLoupe` 聚合为 256 维全局向量 |
| STN | Spatial Transformer Network | 空间变换网络（`STN3d`），对输入 NDT 单元中心坐标进行刚性对齐学习 |
| KDTree | k-Dimensional Tree | k 维空间索引树，用于难负样本挖掘与最近邻召回率评测 |

## 为什么重要

在激光雷达大尺度回环检测与重定位任务中，直接处理原始点云不仅计算开销大，还缺少对局部几何分布形状的显式刻画。NDT-Transformer 借鉴 PointNetVLAD 的检索管线，但将输入替换为更紧凑的 12 维 NDT 单元（3 维中心坐标 + 9 维协方差矩阵），并用自注意力编码单元间的上下文关系，为 3D 点云地点识别提供了轻量化且保留局部几何二阶矩信息的典型结构参考。

## 核心机制与资料入口

仓库结构紧凑（共 12 个文件），完整覆盖数据索引构建、模型训练与召回率评测：

1. **NDT 数据加载与预处理（`loading_pointclouds.py`、`generating_queries/`）**：`generate_training_tuples_baseline.py` 与 `generate_test_sets.py` 沿用 Oxford RobotCar 划分规则生成 `training_queries_baseline.pickle`、`test_queries_baseline.pickle` 及评测库/查询集索引；`load_pc_file()` 读取二进制 `*_ndt.bin`（float64，按 `N x 12` 重塑），通过 `scipy.ndimage.zoom` 重采样至固定 `2000` 个 NDT 单元，并将第 3–11 列协方差特征乘以 `1000`。
2. **网络结构（`models/NDTNetVlad.py`、`Transformer.py`、`NetVLAD.py`）**：`NDTNetVlad` 先将输入拆分为 3 维位置与 9 维协方差，位置经 `STN3d` 变换后与协方差拼接，通过 `Conv2d(12, 256)` 映射并送入 3 层 4 头 `nn.TransformerEncoder`；随后将浅层特征与注意力输出拼接，经 `Conv2d(512, 1024)` 升维后送入 `NetVLADLoupe`（64 个聚类中心 + `GatingContext` 上下文门控），输出 256 维全局特征描述符。
3. **训练与评测入口（`train.py`、`evaluate.py`、`loss/loss.py`）**：`train.py` 支持 `triplet_loss` 与 `quadruplet_loss`（默认四元组损失，2 个正样本 + 18 个负样本 + 1 个异源负样本），并在第 5 个 epoch 后定期更新全库潜在向量缓存以通过 `KDTree` 检索难负样本；`evaluate.py` 加载 `log/Transformer_skip.pth.tar` 并按跨趟遍历统计 Recall@N（N=1..25）与 Top 1% Recall。

### 模型与检索流程

```mermaid
flowchart LR
    A["*_ndt.bin (N x 12: 均值+协方差)"] --> B["load_pc_file (zoom 至 2000 单元, 协方差x1000)"]
    B --> C["STN3d (对齐 3D 中心坐标)"]
    C --> D["Conv2d(12->256) + 3层 TransformerEncoder"]
    D --> E["特征拼接 + Conv2d(512->1024)"]
    E --> F["NetVLADLoupe (64 聚类 + GatingContext -> 256D)"]
    F --> G["train.py (Quadruplet Loss + KDTree 难负样本)"]
    F --> H["evaluate.py (KDTree 检索计算 Recall@N)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "train.py / evaluate.py"
    participant Data as "loading_pointclouds.py"
    participant Net as "NDTNetVlad (Transformer + NetVLADLoupe)"
    participant Loss as "loss.py / KDTree"
    CLI->>Data: 加载 pickle 查询字典与 *_ndt.bin 文件
    Data-->>CLI: 返回缩放与重采样后的 (B, 1, 2000, 12) 张量
    CLI->>Net: "forward(feed_tensor)"
    Net->>Net: "Transformer: STN3d 对齐坐标 + TransformerEncoder 编码"
    Net->>Net: "NetVLADLoupe: 软分配聚合并经 GatingContext 投影"
    Net-->>CLI: 输出 256 维全局描述符向量
    alt 训练模式 (train.py)
        CLI->>Loss: "quadruplet_loss() 计算三元组与双负样本铰链损失"
        Loss-->>CLI: 反向传播并定期保存 checkpoint
    else 评测模式 (evaluate.py)
        CLI->>Loss: 构建 KDTree 检索查询集与数据库最近邻
        Loss-->>CLI: 写出 Recall@N 与 Average Top 1% Recall
    end
```

> 图依据：本时序图依据 `train.py`、`evaluate.py`、`loading_pointclouds.py`、`loss/loss.py`、`models/NDTNetVlad.py`、`models/Transformer.py` 与 `models/NetVLAD.py` 的实际函数调用绘制。

## 工程实践

- **硬编码路径与 GPU 编号**：`train.py`、`evaluate.py`、`config.py` 与 `generating_queries/*.py` 中多处硬编码了 `dataset_folder='/home/kevin/DATA/'`、`CUDA_VISIBLE_DEVICES`（`evaluate.py` 第 3 行设为 `"0, 1"` 后在第 12 行被覆盖为 `"3"`）以及训练权重名 `Transformer_skip.pth.tar`，复现前需按本地路径与显卡编号修改。
- **配置变量命名不一致提示**：静态阅读发现 `train.py` 的 CLI 参数将边缘参数写入 `cfg.MARGIN1` 与 `cfg.MARGIN2`，但训练调用处 `loss_function(...)` 读取的是 `config.py` 中定义的 `cfg.MARGIN_1` 与 `cfg.MARGIN_2`；若修改命令行 `--margin_1` / `--margin_2` 期望覆盖默认值，需核对并统一字段名。
- **数据格式约定**：输入并非原始 `.bin` 激光点云，而是预先体素化并统计好 NDT 均值和 3x3 协方差的 `cloud_*_ndt.bin` 文件，且脚本内 `df.append` 语法针对早期 `pandas` 版本编写。

## 局限

本页基于提交 `51f90dfa4cff` 的全部源码静态核对，未下载 README 所附 Google Drive 预训练权重或 Oxford RobotCar NDT 数据集，也未实际运行训练与召回率评测脚本；代码虽为 MIT 许可，但实际复现仍受外部数据集访问与旧版依赖库兼容性制约。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/dachengxiaocheng/NDT-Transformer)
- [核对的 README](https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/README.md)
- [训练入口 train.py](https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/train.py)
- [评测入口 evaluate.py](https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/evaluate.py)
- [Transformer 编码模块](https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/models/Transformer.py)
- [全局配置 config.py](https://github.com/dachengxiaocheng/NDT-Transformer/blob/51f90dfa4cffc207bdac23d9c669046d8deb7ea6/config.py)
- [档案与版本信息](../../sources/repos/repo-dachengxiaocheng-ndt-transformer.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

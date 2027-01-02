---
type: entity
project_id: 360-jepa
arxiv: "2612.22573"
project: https://deepcybo-physai.github.io/360-JEPA/
code: https://github.com/DeepCybo-PhysAI/360-JEPA
weights: https://huggingface.co/Sofilyzia/360-JEPA
dataset: https://huggingface.co/datasets/Sofilyzia/PanoEnhance-10K
tags: [vision, panoramic-vision, self-supervised-learning, jepa, whu, zgca, hust, hit, nju, deepcybo, scut, buaa, zju]
topic: [perception]
status: complete
updated: 2027-01-02
summary: "在完整球面上用同一物理射线的跨朝向特征预测，适配预训练视觉骨干并提高倾斜全景的感知鲁棒性。"
sources:
  - ../../sources/papers/360-jepa.md
  - ../../sources/sites/360-jepa.md
  - ../../sources/repos/360-jepa.md
  - ../../sources/models/360-jepa.md
  - ../../sources/datasets/panoenhance-10k.md
original:
  - ../../sources/papers/360-jepa.md
related:
  - ../methods/visual-representation-learning.md
  - ../methods/robot-visual-perception.md
  - paper-rcl-2508-10104-dinov3.md
authors:
  - "Yao Zhang"
  - "Shijie Lian"
  - "Bin Yu"
  - "Haishan Liu"
  - "Changti Wu"
  - "Hang Phung"
  - "Zheng Hu"
  - "Ruoqi Yang"
  - "Tao Luo"
  - "Kai Hu"
  - "Yichao Du"
  - "Zhirui Zhang"
  - "Zhaoyang Zeng"
  - "Jingdong Wang"
  - "Yu Wu"
  - "Kai Chen"
---

# 360°-JEPA：用跨朝向特征预测适配全景视觉骨干

> 署名核对（2027-01-02）：[arXiv:2612.22573v4 作者元数据](https://arxiv.org/abs/2612.22573v4)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

360°-JEPA 用已知球面旋转对齐同一物理射线，让旋转全景的学生编码器预测教师特征，从而用无标注全景适配预训练视觉骨干。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| JEPA | Joint-Embedding Predictive Architecture | 从上下文预测目标特征 |
| ERP | Equirectangular Projection | 用等间隔经纬度把球面摊成 2:1 图像 |
| ViT | Vision Transformer | 对图像 patch 编码的 Transformer 骨干 |
| EMA | Exponential Moving Average | 用学生参数的指数滑动平均更新教师 |
| mIoU | Mean Intersection over Union | 对语义类的交并比取均值 |
| MAE | Masked Autoencoder | 此处用遮盖区域的像素重建做对照 |

## 为什么重要

全景相机倾斜时，同一物体可从赤道移到极区。即使从同一光心仍能看到同一组射线，摊平后的形状也可能严重拉伸，导致平面图像上预训练的骨干特征漂移。作者研究能否用这个已知的几何变化生成监督，改善全景分割和几何估计，同时保留原骨干结构。

| 项目 | 核心信息 |
|---|---|
| 论文 | *360°-JEPA: Latent Prediction Is All You Need*，[arXiv v2](https://arxiv.org/abs/2612.22573v2)，2026-12-15 |
| 署名 | 第一作者 Yao Zhang，通讯作者 Yu Wu、Kai Chen。完整顺序见[论文归档](../../sources/papers/360-jepa.md) |
| 机构 | 武汉大学、北京中关村学院、华中科技大学、哈尔滨工业大学、南京大学、华东师范大学、中关村人工智能研究院、机智赛博、华南理工大学、北京航空航天大学、浙江大学 |

## 核心原理

1. **构造配对视图。** 学生以随机轴和 0–90° 的旋转角采样 256×512 ERP。默认每个象限遮盖一个 8×8 patch 块（整幅图 512 个 patch 中遮盖 256 个）。教师在正立坐标系编码完整 384×768 ERP，保留更密的特征格点。
2. **在同一条射线上取教师目标。** 若两坐标系到原全景的旋转为 `R_S` 和 `R_T`，学生射线 `u` 对应教师射线 `R_T⁻¹ R_S u`。将方向投影回教师 ERP 后做经度周期的双线性采样。这个几何对应在连续球面上精确，离散 patch 网格需插值。
3. **预测可见及遮盖位置。** 12 层、宽度 384 的预测器从学生可见 token 和查询位置预测目标。C 用 L1 回归归一化教师特征，P 用交叉熵匹配 8,192 个学习原型上的教师分布。两组损失各自按纬度余弦加权归一化，再以遮盖 1.0、可见 0.5 合成。教师停梯度，由 EMA 更新。可见射线也有学习信号，因为同一方向在另一坐标系投影拉伸不同，完整教师还看到更多上下文。

### 流程总览

```mermaid
flowchart LR
  pano["同一张完整球面全景"]
  low["旋转 ERP 256×512"]
  high["正立 ERP 384×768"]
  student["学生 ViT：只编码可见 patch"]
  teacher["EMA 教师：编码完整全景"]
  pred["预测器：查询可见与遮盖位置"]
  align["按物理射线在教师网格插值"]
  loss["按立体角加权的连续或原型损失"]
  frozen["冻结学生：提取下游特征"]
  pano --> low --> student --> pred --> loss
  pano --> high --> teacher --> align --> loss
  low -->|"网格方向与旋转"| align
  loss -->|"反向传播"| student
  loss -->|"反向传播"| pred
  student -->|"EMA 参数"| teacher
  student -->|"适配结束"| frozen
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant T as train.py
  participant D as pano_jepa.data
  participant G as pano_jepa.geometry
  participant M as pano_jepa.models
  participant F as encoder.pt
  participant E as extract.py
  T->>D: 读取训练清单及成对低高分辨率 ERP
  T->>M: 创建学生和预测器，复制学生作为教师
  loop 每次优化更新
    T->>G: 生成四象限遮盖、旋转学生视图
    T->>M: 教师无梯度编码完整高分辨率视图
    T->>G: 周期插值教师特征或原型 logits，并取面积权重
    T->>M: 学生编码可见 token，预测器输出遮盖和可见目标
    T->>T: 计算损失并更新学生及预测器
    T->>M: 用 EMA 更新教师和概率分支教师头
  end
  T->>F: 保存学生权重
  E->>M: 用 YAML 和学生检查点构建骨干
  E->>D: 读取并归一化完整输入
  E->>M: 以完整输入提取 patch token
  E->>E: 保存 16×32×1024 特征张量
```

训练时的对齐由 `geometry.warp` 实现，先在水平方向补周期列再执行网格插值。`extract.py` 读图用的是 `pano_jepa.data` 模块的 `read_erp` 和 `normalize`，训练数据类负责在训练时调用相同读图函数。依据[源码归档](../../sources/repos/360-jepa.md)静态核对。

## 工程实践

- **适配配置。** 默认 AdamW，学生学习率 2×10⁻⁵，预测器 10⁻⁴，权重衰减 0.04，教师动量 0.996。85,000 张清单按全局 batch 32 取 84,992 张，执行 2,656 次更新。发布代码包括 DINOv3-L 的 C/P 和 V-JEPA 2.1-L 的 C 配置。三套训练配置均用 V-JEPA 检查点初始化兼容的预测器参数。
- **资源口径。** 表 25 的 DINOv3-L 一遍适配在 4×A100 上为 C 1.22、P 1.31 GPU 小时，单卡 RTX PRO 6000 的 C 记录为 24.6 分钟。该成本从已有预训练参数起算。附录 C.2 的 ViT-L 同骨干、同分辨率前向计算量为 335.81 GFLOPs，部署时只使用学生，完整感知还需任务读出和输入处理。
- **开放范围。** [MIT 源码](../../sources/repos/360-jepa.md)包含训练、特征提取、冻结评测和数据准备。三个[公开学生权重](../../sources/models/360-jepa.md)受 DINOv3 License 约束，MTPano 变体另有 Apache 2.0 上游权重来源。恢复数据 [PanoEnhance-10K](../../sources/datasets/panoenhance-10k.md) 为 CC BY-SA 4.0。Pano85K 需依清单自行组装，评测也需另行取得 Stanford2D3D。姿态轨道需要两个未随发布提供的本地 OmniEgoPose V5 indoor 数据目录。

## 实验与评测

360RepBench 冻结编码器，涵盖 14 项。Stanford2D3D 的场景类任务使用 1,000/40/373 张训练、验证和 Area 5 测试全景。分割与深度用 256×512 输入和八轮训练的线性读出，旋转分割对同一测试场景和有界旋转重采样。极区分数只计从低纬移动到高纬的方向。跨经线检测和实例分割另用周期 ViTDet Mask R-CNN，人姿态评测使用标注框。其余轨道包括 PanoEnhance-10K 的三项仅特征恢复、极区分割和三项无需训练新头的球面诊断（射线匹配、局部视野航向、倾斜房间检索）。

| DINOv3-L 冻结骨干，原文表 2–3 | 正立 mIoU | 旋转 mIoU | 极区 mIoU | 深度 δ₁ (%) |
|---|---:|---:|---:|---:|
| 未适配 | 51.00 | 46.08 | 19.72 | 67.25 |
| 360°-JEPA-P | 52.38 ± 0.26 | 51.54 ± 0.61 | 46.78 | 76.33 ± 0.99 |
| 360°-JEPA-C | 51.60 ± 0.19 | 50.04 ± 0.22 | 45.36 | 78.19 ± 0.10 |

适配行除极区单种子外为三种子的均值 ± 样本标准差。δ₁ 衡量预测与真值的较大者除以较小者小于 1.25 的比例。论文的跨数据实验还分别为 Structured3D、Matterport3D、SynPASS、DensePASS 和 Deep360 拟合各数据集的读出。

在 V-JEPA 2.1-L 的三种子消融（表 5）中，学生与教师一起旋转时旋转 mIoU 为 33.04，只把可见目标换成跨坐标教师即达 46.10，两类目标都换成跨坐标教师得到 46.69。DINOv3-L 的同坐标 P/C 对照已分别达到 50.33/48.85 旋转 mIoU，换用跨坐标目标后再分别增约 1.2 点。适配收益受初始化和比较基线影响。

## 结论

**在有完整球面观测、能对齐同一光心射线的条件下，跨朝向可见特征监督是降低极区投影漂移的主要信号。**

1. 保留同旋转教师作为对照，用倾斜分割、极区分割及冻结骨干的射线匹配来测几何收益。
2. 同一 DINOv3-L 上优先用 P 作为语义分割起点，用 C 作为深度和方向匹配起点。单独验证依赖任务的失败切片。
3. 匹配传感器会遭遇的旋转范围。以重力对齐深度为重点时，比较有界倾斜与全旋转训练。
4. 核算部署预算时，单独测学生、任务头和全景输入处理。训练显存与适配耗时不能替代机载测量。

## 与其他工作对比

- **同预算对照。** 表 2 在同一 85k 清单和更新数下比较了 ViT-L 的 MAE、iBOT、普通 JEPA 和同帧旋转。V-JEPA 2.1-L 的 MAE 与同帧 iBOT 分别为 30.43 和 33.34 旋转 mIoU，C 为 46.69。球面 EquiSSL 属于不同骨干和训练预算（100 轮），其射线匹配误差更低，冻结语义读出属于另一能力维度。
- **已有全景骨干。** 对伪标签蒸馏的 MTPano-140k 续训一遍 C，保持其上游初始化，旋转 mIoU 从 46.05 升至约 51.82，深度 δ₁ 从 80.29% 升至 84.09%（附录 K）。论文还报告同配方在 16 个骨干中改善了 15 个的旋转分割，以及 DINOv3 扩到 6.7B 时正立/旋转分割为 54.98/54.49。这些结果对应原文的冻结读出与训练预算。

## 局限与风险

- 固定光心纯旋转是监督的几何前提。相机平移产生的视差、动态物体、遮挡和不完整视野需另行处理。该论文评测止于视觉表征和读出。
- 对齐预测器输出约束了跨朝向分歧，裸编码器的等变性只能通过实证诊断核对。全旋转训练在倒置输入上更稳定，也会减弱有界倾斜配方保留的重力相关深度线索。
- 16 像素步长损失了部分高频细节。论文把仅特征恢复与像素跳连版本单独报告。雨、雾和噪声配对来自合成，真雨雾与传感器退化需单独评测。
- 并非所有任务均受益，DINOv3-L 原权重的人姿态读出优于 C/P 三种子均值。室内偏重的数据长训可能引起户外性能退化。

## 关联页面

- [视觉表征学习](../methods/visual-representation-learning.md) — 冻结特征、适配与任务读出如何分开验证。
- [机器人视觉感知流程](../methods/robot-visual-perception.md) — 将感知读出接到标定和机器人任务坐标。
- [DINOv3](paper-rcl-2508-10104-dinov3.md) — 全景适配的重要初始化与平面特征基线。
- [模型架构纵深路线 Stage 2](../../roadmap/depth-model-architecture.md#stage-2-感知编码视觉骨干与表征接口) — 视觉骨干、表征接口与多模态融合。

## 参考来源

- [论文 v2 与通读记录](../../sources/papers/360-jepa.md)
- [官方项目页与发布记录](../../sources/sites/360-jepa.md)
- [官方源码与数据准备](../../sources/repos/360-jepa.md)
- [学生编码器权重](../../sources/models/360-jepa.md)
- [PanoEnhance-10K 数据卡](../../sources/datasets/panoenhance-10k.md)

## 推荐继续阅读

- [360RepBench 官方轨道指南](https://github.com/DeepCybo-PhysAI/360-JEPA/blob/af95f98c8347b56466fa90742b88426cc5fbc611/repbench/README.md)

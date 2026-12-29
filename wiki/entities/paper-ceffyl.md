---
type: entity
project_id: ceffyl
arxiv: "2612.11240"
project: https://rhodriguerrier.github.io/CEFFYL/
code: https://github.com/rhodriguerrier/CEFFYL
weights: https://huggingface.co/rhodriguerrier/CEFFYL
tags: [paper, point-tracking, amodal, computer-vision, university-of-bristol, meta]
status: complete
updated: 2026-12-29
summary: "以两帧中的可见与自遮挡表面映射到共同规范姿态，再用几何邻域与学习描述符建立长期点对应；官方公开训练代码、4 个检查点及 Showground 评测集。"
original: ../../sources/papers/ceffyl_arxiv_2612_11240.md
sources:
  - ../../sources/papers/ceffyl_arxiv_2612_11240.md
  - ../../sources/sites/ceffyl.md
  - ../../sources/repos/ceffyl.md
related:
  - ../methods/robot-visual-perception.md
  - ./paper-c4rt.md
  - ./paper-track4world.md
  - ../methods/visual-3d-reconstruction.md
  - ../../roadmap/depth-real2sim.md
---

# CEFFYL：面向长期点跟踪的可变形物体规范形状建模

## 一句话定义

不是沿着连续帧递推像素位置，而是将查询与目标帧中的物体映射回共同静止姿态的三维坐标，然后按照对应表面位置寻找匹配点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| CEFFYL | Canonical shape Embeddings and Feature Filtering to Yield Long-term point tracks | 规范形状嵌入及特征重排 |
| DPT | Dense Prediction Transformer | 稠密输出头 |
| SAM | Segment Anything Model | 物体掩膜 |
| OA | Occlusion Accuracy | 遮挡预测准确率 |
| AJ | Average Jaccard | 同时考虑可见性与位置的跟踪指标 |

## 为什么重要

| 核心信息 | 内容 |
| --- | --- |
| 机构 | 布里斯托大学、Meta Reality Labs Research |
| 作者 | Rhodri Guerrier、Ahmad Darkhalil、Adam W. Harley、Dima Damen |
| 版本 | arXiv v1，2026-12-07；项目页注明 ICLR 2027 |
| 开放资源 | 官方训练/评估实现、四套检查点与 Showground 数据 |

在形变强且反复自遮挡的对象上，外观特征或相邻帧运动可能不再对应同一表面。规范形状提供了跨时间的几何锚点。Meta 作者参与属咨询角色，论文明确称 Meta 未访问模型与数据。

## 核心原理

每个像素对应四层多交点规范坐标、占据、置信度和 64 维描述符。查询和目标帧成对输入，SAM3 提供目标裁剪，冻结 DINOv2 ViT-L 对 518×518 图像提取 37×37 个 token。四层空间与四层时序块经 64 个聚合 token 交换信息，再用 DPT 头恢复稠密输出。时序 token 是帧对内的聚合，不是已验证无限长在线记忆。轨迹对每个目标帧独立匹配，不要求相邻帧递推位置。

```mermaid
flowchart LR
    A["查询帧、目标帧"] --> B["SAM3 掩膜与裁剪"]
    B --> C["冻结 DINOv2"]
    C --> D["空间注意力与帧对聚合"]
    D --> E["DPT：规范点图、占据、置信度"]
    D --> F["DPT：局部描述符"]
    E --> G["规范空间近邻候选"]
    F --> H["描述符重排"]
    G --> H
    H --> I["目标像素与自遮挡层"]
```

训练先用合成数据的表面交点和占据监督学习规范几何，再冻结几何网络训练描述符。VarenPoser 1,171 段中使用 1,160 段，每段 120 帧的稀疏点图；作者在单张 H100/ GH200 平台约 12 小时训练默认马模型。

## 工程实践

已公开代码以 [固定提交 b65975eb](https://github.com/rhodriguerrier/CEFFYL/tree/b65975eb7cda1d04a663dc072aa2ff3d1683725f) 为核查对象。两个训练脚本分别进行几何/占据及冻结后的描述符训练。评测入口读取预先生成过掩膜和裁剪的 Horse10、Showground（不直接接受任意原始视频）。默认匹配使用 25 个几何候选；实现与论文硬占据筛选不同，低占据候选距离乘十。输出时丢弃层索引，使用已标注可见点计算距离指标；不能据此重现论文全部遮挡指标。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant CLI as point_track_eval_CEFFYL.py
    participant DS as SGBenchmark或Horse10
    participant DINO as DINOv2
    participant Net as SpatioTemporalNetwork
    CLI->>DS: 读取标注、裁剪和映射框
    loop 每个目标帧
        CLI->>DINO: run_inference编码查询和目标
        DINO->>Net: patch tokens与归一化图像
        Net-->>CLI: canonical点图、occupancy、desc
        CLI->>CLI: 距离加权、近邻候选、描述符重排
        CLI->>CLI: 恢复原图坐标
    end
    CLI->>CLI: 可见标注点d_avg与逐视频平均
```

静态核查 27 个 Python 文件 AST 通过；未执行模型、不声称 GPU 或真实环境复现。四套权重各约 777 MB，Showground 三包约 15.82 GB。VarenPoser 上游训练资产需要独立获取；狗猫合成集匿名 API 返回 401。

## 评测

论文表 1、表 3，d_avg 在图像归一化至 256×256 后，对可见点在 1/2/4/8/16 像素阈值内的比例取平均。不是米制三维轨迹误差。

| 方法 | Horse10 | PFERD | SG Horse | SG Dog | SG Cat |
| --- | ---: | ---: | ---: | ---: | ---: |
| AllTracker + SAM3 | 54.3 | 65.5 | 47.1 | 51.2 | 36.1 |
| DualPM | 53.5 | 74.9 | 54.2 | — | — |
| CEFFYL-Horse | 63.4 | 83.9 | 62.3 | 55.3 | 36.5 |
| CEFFYL-Joint | 65.0 | — | 62.5 | 65.5 | 55.6 |

马模型在三个马数据集相对于同裁剪 AllTracker 提升 9.1/18.4/15.2 个百分点。联合模型比基线 SG All 44.8 提升至 61.2。删除三维几何，Horse10/SG Horse 降至 44.9/50.1。主 PFERD 评测有动作来源重叠，附录单独未见马 ID=3 得 88.6（AllTracker+SAM3 67.3）。Showground 30 条视频，每五帧标注，含可见、遮挡及出视野；点数和视频统计不代表独立全任务成功率。

## 对比

CEFFYL 将两帧对应放在同一规范形状，Track4World 则关注世界坐标中的稠密运动；两个任务输出不能直接互换。

## 结论

- 规范几何比单纯增强图像特征更能解释报告中的长期跟踪收益。
- 跨类别优势来自类别数据或联合训练；单独马模型对猫的定量收益有限。
- 需要目标掩膜，严重遮挡和其他物体遮挡仍是限制；预测的隐藏表面不等于测量。
- 该方法不是世界坐标系米制运动估计，也不是可仿真的碰撞网格或机器人控制器。

## 局限与风险

官方公开检查点为 CC BY-NC 4.0；新增代码根许可文件未见，第三方许可独立。Showground 视频帧 CC BY/CC BY-SA，标注、裁剪框及掩膜许可作者标为待定。项目页摘要与论文个别基线差值不一致，正文以论文表 1 为准。官方报告的计算时间与精度未独立复现。

## 关联页面

- [机器人视觉感知流程](../methods/robot-visual-perception.md)：区分图像对应与可验证的空间观测。

- [C4RT](paper-c4rt.md)：完整表面预测与时间对应。
- [Track4World](paper-track4world.md)：世界坐标稠密运动估计。
- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [Real2Sim](../../roadmap/depth-real2sim.md)：几何先验需要独立实测验证。

## 参考来源

- [论文原文与附录](../../sources/papers/ceffyl_arxiv_2612_11240.md)
- [项目页](../../sources/sites/ceffyl.md)
- [源码及权重归档](../../sources/repos/ceffyl.md)

## 推荐继续阅读

- [原论文](https://arxiv.org/pdf/2612.11240v1)：§3 规范对应与附录 A.3–A.7。

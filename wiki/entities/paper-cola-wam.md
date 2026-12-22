---
type: entity
project_id: cola-wam
arxiv: "2612.26488"
project: https://colawam.github.io/
tags: [paper, manipulation, world-action-model, nudt, pku, whu, szu]
status: complete
updated: 2026-12-22
original:
  - ../../sources/papers/colawam-arxiv-2612-26488.md
  - ../../sources/sites/colawam-project.md
sources:
  - ../../sources/papers/colawam-arxiv-2612-26488.md
  - ../../sources/sites/colawam-project.md
related:
  - ../concepts/world-action-models.md
  - paper-jepa-wam.md
  - paper-lawam.md
  - paper-fast-wam.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
summary: "将冻结 DINOv3 与 DA3 的多视角历史特征压缩成任务条件化的 128 个视觉 token；训练联合预测未来残差与动作，推理省去未来残差分支。"
---

# CoLa-WAM：面向实时世界动作模型的任务感知紧凑潜表示

## 一句话定义

先压缩与操作任务相关的语义和几何特征，再用未来特征预测监督动作学习；部署时只生成动作，不生成未来视频或未来残差。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| WAM | World Action Model | 世界动作模型 |
| TASC | Task-Aware Spatiotemporal Compression | 任务感知时空压缩 |
| MoT | Mixture-of-Transformers | 多专家 Transformer |
| DA3 | Depth Anything 3 | 几何视觉特征编码器 |
| KV | Key–Value | 注意力键值缓存 |
| OSC | Operational Space Control | 操作空间控制 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 论文 | CoLa-WAM: Learning Compact Task-Aware Latents for Real-Time World Action Models；2026-12-16，arXiv v1 |
| 作者 | Zhinan Yu、Yuhang Huang、Yijie Tang、Xuan Lv、Zhiyuan Yu、Junyan Xu、Zheng Qin、Jiazhao Zhang、Yongjun Wang、Renjiao Yi、Chenyang Zhu、Ruizhen Hu、Kai Xu |
| 机构 | 国防科技大学、北京大学前沿计算研究中心（CFCS）、军事科学院国防科技创新研究院、武汉大学、深圳大学、中国科学院（Institute of AI for Industries） |
| 平台 | LIBERO 单臂仿真；G2 双臂机器人 |
| 一手资料 | [项目主页](https://colawam.github.io/) · [论文全文](https://arxiv.org/html/2612.26488v1) · [PDF](https://arxiv.org/pdf/2612.26488v1) |
| 开源 | 官网 Code 按钮为 Coming Soon；项目网站源文件不等于训练代码 |

## 为什么重要

稠密潜空间不生成像素，却仍可能把大量与当前任务无关的背景特征送进 Transformer。CoLa-WAM 的目标是把视觉计算预算集中在当前要操作的物体、目标和粗粒度空间布局；并将未来预测的额外开销留在训练阶段。

## 核心机制

- 两个冻结视觉编码器分别提供语义与几何表示，语言和本体状态共同影响视觉聚合。
- 官方附录表 5 的两视角、三时刻配置：DINOv3 的 1176 个 patch token 和 DA3 的 1536 个 patch token，经每视角粗网格与任务注意力聚合、历史融合成为各 64 个 token，总数 2712→128。此为 token 数压缩，不是整体计算量缩减倍数。
- 历史帧缺失时使用掩码，不凭空生成历史；无有效历史时直接保留当前表示。动作状态 token 与视觉 token 保持不同职责。
- MoT 的物体、几何与动作专家共同学习，但动作 token 只能读当前视觉上下文和自身动作组，不能读取未来残差。训练的未来特征监督有助于学习表征，而不是在线用生成的未来画面挑选动作。
- 部署保留当前视觉专家与动作专家，用缓存避免反复处理相同上下文；未来残差与重建分支不执行。

## 流程总览

```mermaid
flowchart TD
    A["多视角 RGB 与历史"] --> B["冻结 DINOv3 和 DA3"]
    C["文字任务与当前机器人状态"] --> D["TASC 压缩与融合"]
    B --> D
    D --> E["紧凑当前视觉上下文"]
    E --> F["视觉专家与 KV 缓存"]
    F --> G["动作专家"]
    C --> G
    G --> H["动作块"]
    E --> I["训练期未来特征残差监督"]
    J["示范中的未来观测"] --> I
    I -.-> D
```

## 实验与评测

| 评测 | CoLa-WAM | 比较与条件 |
| --- | ---: | --- |
| LIBERO | 98.8% | 四套件 40 任务、每任务 50 次，单评测种子；LaWAM 98.6%，JEPA-WAM 96.7% |
| LIBERO-Plus | 87.4% | 10,030 个扰动实例，不再微调；ACoT-VLA 86.6%，π0.5 + JEPA 86.3% |
| G2 真机叠碗 | 16/20 | π0.5 12/20，Fast-WAM 9/20 |
| G2 真机倒水 | 12/20 | π0.5 8/20，Fast-WAM 6/20 |
| G2 真机清桌 | 18/20 | π0.5 16/20，Fast-WAM 14/20 |
| G2 真机合计 | 46/60（76.7%） | 同一批 150 条示范、相同初始状态；对照 36/60、29/60 |

消融结果说明压缩本身不是唯一因素。LIBERO-Plus 去掉未来监督后为 83.11%（完整模型 87.42%）；去掉压缩后为 81.9%，去事件监督后为 80.8%。仅使用 DINOv3 为 86.5%，仅使用 DA3 为 84.5%。视觉预算 64、128、256 token 分别为 86.16%、87.42%、86.97%，并非越多越好。机器人初态扰动仅 61.87%，仍有明显短板。

## 与其他方法对比

与 LaWAM 的未来子目标路线不同，CoLa-WAM 的动作组不访问未来残差；与 Fast-WAM 相同的是部署不再生成未来观测，但其视觉特征聚合机制和视觉编码骨干不同。比较时不能仅凭参数量推断延迟。

## 工程实践

| 检查项 | 已公开证据 |
| --- | --- |
| 仿真观测 | 第三人称与腕部两个 RGB 视角，224×224；当前与两个历史时刻 |
| 动作接口 | LIBERO 16 步 7 维 OSC 动作块；前三维累计平移、接下来三维累计旋转的轴角表示，最后一维夹爪；执行前 8 步再规划 |
| 真机 | G2 头部与左右腕部三个 RGB 相机、双臂及双夹爪；真机逐关节索引和实际执行频率未公开 |
| 推理测量 | RTX 4090D、batch=1、FP32、预热后从 CPU 内存图像/状态到 CPU 内存动作；指令 embedding 已缓存 |
| 参数口径 | B 型约 0.47B：172.3M 冻结视觉编码器 + 299.4M 可训练策略；另有被冻结且缓存的 Cosmos-Reason1-7B 语言编码器，不在 0.47B 内 |
| 源码运行时序图 | **不适用**：官网尚未发布训练/推理源码；上图依据论文结构，不是实测源码调用链 |

16.5 ms/块约 60.6 块/秒，是预热后的计算吞吐口径；编译后的 10 步去噪为 25.2 ms/块。并非电机指令、感知采样或真机闭环重规划频率。表 10 分段同步耗时总和 16.7 ms，包含视觉编码 8.2 ms 与策略 7.3 ms；与整体计时的 16.5 ms 区分。不要把项目网站的成功案例视频（21 个成功回合）当成全部 60 次试验。

## 局限与风险

- 没有跨本体大规模预训练证据，论文明确单一模型尚不能泛化到多个本体；精细可变形物体也不能可靠建模。
- 仿真评估的初态扰动和物体布局弱于若干对照；基准的部分对照数值来自其他论文，并非所有方法同一硬件复跑。
- 论文已给出算法及训练配置、但截至 2026-12-22 官网代码仍待发布。没有核实到该策略权重或真机部署实现；未独立复现其结果。
- 0.47B 参数不代表整套系统只需这一规模的计算/内存，尤其新指令编码开销与缓存冷启动未计入所报告的计时。

## 结论

CoLa-WAM 最有价值的是在训练期引入世界预测，在执行期使用紧凑、任务条件化的当前表示。

- 21.2 倍是视觉 token 数缩减，比实际延迟缩减更大。
- 60 Hz 是动作块生成能力，不是控制器频率。
- 同条件真机任务中的 46/60 是实物操作结果，不是跨本体成功率。
- 等待正式策略源码与权重后，再核验整个部署链的接口、冷启动、显存与真实回合时延。

## 关联页面

- [世界动作模型](../concepts/world-action-models.md)
- [JEPA-WAM：潜空间未来预测](paper-jepa-wam.md)
- [LaWAM：视觉子目标与动作专家](paper-lawam.md)
- [Fast-WAM：训练未来监督与推理路径的分离](paper-fast-wam.md)
- [模仿学习：示范和评测协议](../methods/imitation-learning.md)
- [机械臂操作](../tasks/manipulation.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [原文 §3、§7–8](https://arxiv.org/html/2612.26488v1)：比较 MoT 注意力可见性、动作块表示和计时口径。
- [官方量化结果](https://colawam.github.io/#results)：核对仿真、真机与延迟表。

## 参考来源

- [论文全文核查归档](../../sources/papers/colawam-arxiv-2612-26488.md)
- [项目网页核查归档](../../sources/sites/colawam-project.md)

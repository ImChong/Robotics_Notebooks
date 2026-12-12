---
type: method
tags: [skeleton, action-recognition, open-vocabulary, language-alignment, heterogeneous, contrastive-learning, transformer]
status: complete
updated: 2026-12-12
related:
  - ./imitation-learning.md
  - ./claw.md
  - ./vla.md
  - ./motion-retargeting-gmr.md
  - ./diffusion-motion-generation.md
  - ../entities/paper-unimate.md
  - ../concepts/foundation-policy.md
  - ../concepts/data-flywheel.md
  - ../tasks/locomotion.md
original: ../../sources/papers/universal_skeleton.md
sources:
  - ../../sources/papers/universal_skeleton.md
summary: "骨架动作识别以人体关节序列检索动作标签；Kuang 等 v2 在四类骨架格式上比较闭集和开放词汇识别，未验证机器人骨架。"
---

# Skeleton-Based Action Recognition｜骨架动作识别

## 一句话定义

给定一段骨架关节序列，在预设类别或给定文本候选中识别动作。本文的开放词汇方法匹配候选描述，不是开放式生成动作说明，也不是机器人控制策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| HOV | Heterogeneous Open-Vocabulary | 异构骨架及开放词汇 |
| SSA | Stream-Specific Alignment | 时序流与空间流独立对齐 |
| FGA | Fine-Grained Alignment | 时间片与身体部位级对齐 |
| ZSL | Zero-Shot Learning | 测试候选只含训练未见的类别 |
| GZSL | Generalized Zero-Shot Learning | 已见和未见类别共同竞选 |
| MoCap | Motion Capture | 动捕 |

## 为什么重要

人体演示标注中，采集设备改变可能同时引入关节点布局、观测维度与动作词表差异。两类分布偏移应分别测，不能拿固定同源闭集的 top-1 代表跨骨架或跨语义泛化。

## 主要技术路线

- **图卷积**：把关节连成图，再对邻接和时间关系编码；见 [ST-GCN](https://arxiv.org/abs/1801.07455)。
- **注意力**：对时间或空间 token 编码，注意力本身并不带来拓扑独立或开放词汇。
- **动作–文本匹配**：Kuang 等在统一骨架、时空双流和多粒度对齐上联合训练；用文本候选替代固定分类头。和 [基础策略](../concepts/foundation-policy.md) 的数据问题相关，但不是同一预测目标。

## 核心原理

1. 将 Kinect v1 20 点、Kinect v2 25 点、2D 17 点、MoCap 22 点映射到 31 个统一关节槽位。已观测点保持不变，缺失点用人体运动学先验填补；2D 输入的深度槽补零，不能视作恢复真实深度。
2. 由同一序列派生关节位置、相连关节之差、相邻帧位移。三模态先在相应流内嵌入并融合，再分别以时间 token 与空间关节 token 送入两个 Transformer。
3. 全局样本、单流及局部三层对比学习。SSA 分别把两流全局表示与标签对齐，并约束两流一致性；FGA 对不重叠时间片及语义身体部位池化后，再与该样本标签嵌入对齐，不是逐帧人工时间标注。
4. 推理对归一化全局嵌入与文本候选做余弦排序，不执行训练用的 FGA 损失。

```mermaid
flowchart LR
  A["四类人体骨架"] --> B["统一索引与缺失点填补"]
  B --> C["关节、骨骼、动作差分"]
  C --> D["时空双流 Transformer"]
  D --> E["训练：全局、分流与局部对齐"]
  D --> F["推理：全局嵌入与文本候选排序"]
```

## 工程实践

- **数据身份**：HOV Skeleton 汇集 NW-UCLA、NTU-60/120 的 3D 和 2D 版本以及 HumanML3D。作者将 HumanML3D 文本动作词聚成 400 类，重划 70/30 分类划分；这不是原始 HumanML3D 的生成任务划分。
- **结果口径**：v2 表 V 人体 HumanML3D 仅在 8 个尾部未见类上的 ZSL 为 43.26%；让候选扩到全部 400 类后，GZSL 已见/未见调和均值为 33.24%。表 VI 跨数据集 NW-UCLA 不训分类头的 43.5% 与另训线性分类头的 93.5% 不可混写。
- **开源边界**：官方固定提交 README 列出 MIT 代码、外部数据配置及 Google Drive 检查点。对照 `eval.py` 和 `utils/evaluation.py`，公开表 II 入口是三个指定数据域上的 top-1 检查；不将其当作表 V 的 GZSL 校准入口。

### 官方源码运行时序

```mermaid
sequenceDiagram
  participant U as 使用者
  participant E as eval.py
  participant T as CLIP 标签编码
  participant D as Dataset
  participant M as MultiStreamAlignmentModel
  U->>E: 加载配置、候选类别和检查点
  E->>T: 编码类别文本
  E->>D: 构造指定数据域的 loader
  E->>M: 构造模型并加载检查点
  loop 骨架批次
    D-->>E: 统一化骨架及标签
    E->>M: data 与空文本输入
    M-->>E: 全局骨架表示
    E->>E: 归一化相似度排序并计算 top-1
  end
  E-->>U: 指定数据域指标
```

## 局限

- 人体解剖先验填补只覆盖指定骨架；论文明示没有人形机器人运动学数据验证。
- HumanML3D 多标签 top-1 命中任一真实标签即计正确，不是多标签集合完整率。读取提交中的频次分组实现还要注意，其分母按**预测类别**所在组累计。
- 未下载检查点、未重训模型、未执行真机。官方仓库引用的底层数据与依赖沿用各自许可。

## 关联页面

- [模仿学习](./imitation-learning.md) · [CLAW](./claw.md) · [VLA](./vla.md)
- [骨架重定向 GMR](./motion-retargeting-gmr.md) · [跨拓扑动作生成 UniMate](../entities/paper-unimate.md) · [扩散动作生成](./diffusion-motion-generation.md)
- [基础策略](../concepts/foundation-policy.md) · [数据飞轮](../concepts/data-flywheel.md) · [InfoNCE Geometry](../entities/paper-infonce-geometry.md) · [Locomotion](../tasks/locomotion.md)

## 参考来源

- [Kuang 等论文 v2 及作者代码核对归档](../../sources/papers/universal_skeleton.md)

## 推荐继续阅读

- [官方项目页](https://jidongkuang.github.io/projects/Universal-Skeleton/) · [官方代码](https://github.com/jidongkuang/Universal-Skeleton)
- [ST-GCN 原论文](https://arxiv.org/abs/1801.07455) · [CLIP 原论文](https://arxiv.org/abs/2103.00020)

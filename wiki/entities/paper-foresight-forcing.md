---
type: entity
project_id: foresight-forcing
arxiv: "2611.30963"
project: https://anson2333.github.io/foresight-forcing/
code: https://github.com/anson2333/ForesightForcing
tags: [paper, world-action-model, vla, sjtu, hku, shanghai-innovation-institute, noematrix, fudan, hkust, nus]
status: complete
updated: 2026-11-29
summary: "Foresight Forcing 用冻结 VGGT 的对齐时序特征差分监督空间转移查询，在不读取未来帧或 3D 教师的情况下预测动作块。"
original:
  - ../../sources/papers/foresight-forcing_arxiv_2611_30963.md
sources:
  - ../../sources/papers/foresight-forcing_arxiv_2611_30963.md
  - ../../sources/repos/foresight-forcing.md
  - ../../sources/models/foresight-forcing.md
related:
  - ../methods/generative-world-models.md
  - ../tasks/bimanual-manipulation.md
  - ./robotwin.md
  - ./paper-rcl-2606-19531-imagewam-do-world-action-models-really-need-vide.md
---

# Foresight Forcing：用空间变化监督机器人操作 / Learning Spatial Foresight for Robotic Manipulation

## 一句话定义

把训练期的当前/未来画面做对应对齐，由冻结 3D 模型提取差分，教策略从当前图像、指令与本体状态预测空间变化的潜表示，再用它辅助生成动作块。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 联合学习预测观测和机器人动作 |
| VGGT | Visual Geometry Grounded Transformer | 冻结的训练期空间特征教师 |
| MoT | Mixture of Transformers | 联合处理视觉、条件、查询及动作流 |
| C2R | Clean-to-Random | 干净演示训练，随机场景评测 |
| VAE | Variational Autoencoder | 图像预测分支的潜空间编码器 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 上海交通大学、香港大学、上海创智学院、诺玛矩阵、复旦大学、香港科技大学、新加坡国立大学 |
| 主干 | FLUX.2 [klein] base 4B 加动作专家；论文动作块和训练监督跨度均为 16 |
| 入口 | [原文](https://arxiv.org/html/2611.30963v1) · [项目](https://anson2333.github.io/foresight-forcing/) · [源码](https://github.com/anson2333/ForesightForcing) · [模型](https://huggingface.co/anson233/foresight-forcing) |

## 为什么重要

只学习未来图像不保证动作网络显式利用物体关系变化。这里用对齐后的几何特征变化监督逐位置查询，避免运行时为取得额外几何信息而调用教师；它学的是用于控制的潜表示，不是直接预测可读取的三维坐标或物体轨迹。

## 核心原理

1. **对齐再求差。** 反向 Farnebäck 光流把当前图像变形到未来画面网格，冻结 VGGT 联合编码；特征重采样到学生视觉 token 网格后相减。监督按对齐有效性和变化幅值加权，并约束方向与尺度。
2. **隔绝未来信息。** 空间查询在 MoT 原生块内仅做自注意力，双块之间通过共享 updater 读取当前视觉及语言/本体条件。动作流在训练时与未来图像 token 隔离；以 0.5 概率读取当前视觉，减少只依赖当前帧的机会。
3. **用查询条件化动作。** 图像与动作采用流匹配损失，几何监督逐步升权；部署去掉未来帧、VGGT 和蒸馏头，动作专家同时看当前视觉与转移查询。

```mermaid
flowchart LR
  A["当前多视角图像、指令和本体状态"] --> B["FLUX.2 当前视觉与条件 token"]
  B --> C["共享 updater 更新空间查询"]
  C --> D["动作专家输出动作块"]
  B --> D
  A --> E["训练：光流对齐当前与未来图像"]
  F["训练：未来图像"] --> E
  E --> G["冻结 VGGT 的逐位置特征差"]
  G -. "仅训练监督" .-> C
```

## 源码运行时序图

基于 [固定仓库的 RoboTwin 仿真入口](https://github.com/anson2333/ForesightForcing/tree/6ad053008f2be53617112802c1dfbb0d2a0cd067/experiments/robotwin)，不代表作者真机部署栈。

```mermaid
sequenceDiagram
  participant L as RoboTwin launcher 和 manager
  participant W as eval_robotwin_single
  participant E as 外部 RoboTwin eval_policy
  participant P as WorldActionRobotWinPolicy
  participant M as ImageWAM infer_action
  L->>W: 为任务和阶段启动 worker
  W->>E: 接入策略适配器并传递 checkpoint 和统计量
  E->>P: get_model 构建模型与归一化器
  loop 每步调用 eval
    alt 动作队列为空
      E->>P: 当前 RGB、关节状态及环境指令
      P->>M: 编排相机与归一化状态，预测动作块
      M-->>P: 动作张量
      P->>P: 反归一化并放入待执行队列
    end
    P->>E: take_action 以 qpos 执行一个队列元素
  end
```

## 实验与评测

| 条件 | 作者报告 | 解读 |
|---|---|---|
| LIBERO 与 LIBERO-Plus | 98.5% / 84.5%，ImageWAM 98.4% / 81.6% | 标准版接近饱和；Plus 只用原始 LIBERO 示范训练，相机和机器人初态扰动分别高 5.4、8.7 个百分点；81.6% 来自同协议重评，不是 ImageWAM 原报告的 83.1% |
| RoboTwin 2.0 Full | 干净 94.90%，随机 95.12%，平均 95.01% | 50 任务，每任务每条件 100 回合；无机器人策略预训练不等于未用预训练视觉主干 |
| RoboTwin Clean-to-Random | 干净 87.84%，随机 67.06%，平均 77.45% | 使用 InternData-A1 预训练与额外增强；附录相近增强流程下 ImageWAM 平均 76.00%，随机单项反而为 67.82% |
| 六项真机 | 平均任务分 85.8%，π0.5 为 83.5%，ImageWAM 为 70.2% | 每项 15 回合；混合整任务和逐物件计分，不能换算成 90 次的统一成功率，工具放置失败可由人工放好再继续 |
| 推理成本 | F² 195.01 ms/块，CUDA Graph 后 99.53 ms/块 | 单 H200、BF16、10 步去噪的 CUDA event 中位数；优化后的 ImageWAM 为 80.20 ms，不能当真机端到端延迟 |

## 与其他工作对比

- [ImageWAM](paper-rcl-2606-19531-imagewam-do-world-action-models-really-need-vide.md) 是本文直接基座与对照；新增的是对齐时序差分监督的空间查询，不是把训练期图像预测换成运行时渲染。LIBERO-Plus 消融中无蒸馏 82.3%，差分蒸馏 84.5%。
- [Spatial Forcing](paper-rcl-ref-0f2536c81a1992e3c3b8-spatial-forcing-implicit-spatial-representation.md) 也从几何特征提取训练监督；Foresight Forcing 的明确区分点是同一动作跨度上的多视角对齐时序差分与 WAM 联训。论文标准 LIBERO 平均同为 98.5%，不是全面优胜。

## 工程实践

公开实现包含训练及 LIBERO/RoboTwin 仿真评测；固定版 HF 有三组对应的配置、统计和权重。加载时保持三件套一致，并核对基座、相机拼接布局、动作维数与重规划间隔；HF 固定配置实查显示 Full 为 14/14 维（动作/状态），C2R 为 16/16 维（原始动作和状态各 14 维，经过变换各为 16 维），LIBERO 为 7/8 维。三组不能共用处理器与统计量；此处只核对源码、配置和权重清单，未加载模型。

## 局限与风险

目前公开权重聚焦仿真基准，未核实六项真机专用权重或演示训练数据已发布。训练用的二维流对齐会受遮挡和视角变化影响；由探针绘制的未来点位移不是策略直接可用的三维轨迹。随机场景泛化及优化后推理成本仍有差距。

## 结论

几何差分对鲁棒性有可测增益，但应同时核对训练协议和部署代价。

- 先以 ImageWAM 作同协议对照，比较标准、扰动和单任务结果。
- C2R 要拆开数据增强、续训和几何监督；别只比较未经控制的两个总分。
- 部署预算要针对自己的视觉、本体输入和控制栈测量，不直接套用 H200 单动作块耗时。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：对照训练期预测与实际执行输入。
- [VGGT](paper-vggt-visual-geometry-grounded-transformer.md)：训练期冻结教师提供的几何特征来源。
- [双臂操作](../tasks/bimanual-manipulation.md)：看双臂任务、动作契约和统一评分。
- [RoboTwin](robotwin.md)：区分 Full 与 Clean-to-Random 评测。

## 参考来源

- [论文与实验归档](../../sources/papers/foresight-forcing_arxiv_2611_30963.md)
- [固定版代码](../../sources/repos/foresight-forcing.md) · [权重与配置归档](../../sources/models/foresight-forcing.md)

## 推荐继续阅读

- [作者项目与演示](https://anson2333.github.io/foresight-forcing/)
- [VGGT 官方项目](https://vgg-t.github.io/)

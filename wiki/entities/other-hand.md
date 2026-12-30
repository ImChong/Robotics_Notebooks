---
type: entity
project_id: other-hand
code: https://github.com/Ilniczak/other-hand
repository_owner: Ilniczak
project: https://huggingface.co/spaces/Ilniczak/wrist-camera-check
tags: [repo, dataset, data, lerobot, robotics]
status: complete
updated: 2026-12-30
summary: "用本体关节运动与腕相机全局变化一致性识别 LeRobot 相机错标，不需训练模型；7%与57%分别有明确分母和不同语义。"
original: ../../sources/repos/other-hand.md
sources:
  - ../../sources/repos/other-hand.md
related:
  - ../methods/robot-learning-data-pipelines.md
  - ../methods/behavior-cloning.md
  - ../concepts/embodied-data-cleaning.md
  - ./lerobot.md
---

# Other hand：LeRobot 相机标签的物理一致性审计

[源码](https://github.com/Ilniczak/other-hand) · [在线查询](https://huggingface.co/spaces/Ilniczak/wrist-camera-check) · [固定版调查表](https://github.com/Ilniczak/other-hand/tree/d3f27fd389b2a00eed9681e5ae73caff2e2d66ce/results)

## 一句话定义

用编码器状态推断哪条机械臂在运动，再验证应随该臂运动的腕相机是否出现全局画面变化，从而发现相机与关节命名不一致。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作策略 |
| BC | Behavior Cloning | 行为克隆 |
| CSV | Comma-Separated Values | 固定版调查结果的表格文件格式 |

## 为什么重要

相同图像尺寸与合法字段不保证相机语义一致；合并不同本体或微调已有策略时，相机通道与动作监督错配可能损害泛化。此项目未直接测量模型成功率变化。

## 核心机制

1. 识别 LeRobot v2/v3 的腕相机及本体关节语义，0.4s窗口关节位移绝对值累加，按每臂90分位归一化。每臂最多10个单臂活动片段，对侧≤30%相对活动；至少4个有效片段。
2. 灰度图缩至80×60，帧间差减去全局中位数，再分48个10×10块求平均绝对差，取30百分位；固定相机前局部物体运动不会必然使低活动块都改变。
3. 同侧/对侧活动的中位变化量加0.5后比值；双侧均同向归属为正确、都相反为互换，阈值1.5及其倒数，其余可拒答。单臂取8个高活动片段，要求错误命名腕相机变化<3灰度、候选相机运动证据≥3。不能仅据此断言是相机而非关节命名错误。

```mermaid
flowchart LR
  A["LeRobot 关节状态和视频"] --> B["选择独立活动时间窗"]
  B --> C["灰度差 48块及P30"]
  C --> D["同侧与对侧活动比"]
  D --> E["正确 / 错配 / 拒答"]
  E --> F["核对画面与关节后重命名"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant U as pairing
  participant H as hub
  participant V as video
  U->>H: info and parquet
  U->>U: telling_moments
  U->>V: changes at chosen times
  V-->>U: block changes
  U->>U: verdict
  U-->>U: report / suggested rename_map
```

## 评测与对比

固定版 CSV 复算：

| 子集 | 调查规模 | 明确分类或审核 | 错配 |
|---|---:|---:|---:|
| 双臂 | 940 | 542 | 38/542 = 7.01% |
| 单臂 | 556 | 480 | 31/480 = 6.46% |
| SmolVLA公开子集 | 128 | 121含两路图像 | 69/121 = 57.02% image2不是腕相机 |

SmolVLA 69份中 **67份没有腕相机而采用第二固定机位，2份真实腕相机在image**；不是69份左右写反。自动工具49匹配、2错位、70拒答；结合图像审核52为腕相机、69为固定相机。作者未测量对训练成功率影响。Claude Code 盲标无第二人复核，不是独立人工金标准。

## 工程实践

先读报告及代表视频，验证本体左右侧与相机物理安装，再在训练配置中使用 rename_map，不直接修改数据。固定版本上游测试通过；本地10个Python AST、7个原始非视频单元测试（AST提取）、2个合成verdict断言通过；没有重跑全部网络视频。建议按episode/录制工位分层审计，对不确定结果人工复核。

重定向就绪度取决于上游数据和目标本体。此处的报告和重命名表只覆盖训练输入的相机通道。跨本体复用时，仍需单独核对关节对应和动作表示。

## 局限与风险

只采少量episode，对部分片段交换可能漏报；移动底盘、同步双臂、弱纹理、遮挡或摄像机命名不清导致拒答。调查按owner和下载排序采样、不是随机总体；不同数据许可与当前 revision 需分别核对。MIT源码，不保证数据授权。

## 关联页面

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)
- [行为克隆](../methods/behavior-cloning.md)
- [具身数据清洗](../concepts/embodied-data-cleaning.md)
- [LeRobot](./lerobot.md)

## 参考来源

- [官方README、固定源码及结果核对记录](../../sources/repos/other-hand.md)

## 推荐继续阅读

- [具身数据纵深路线](../../roadmap/depth-embodied-data.md)：从物理一致性检查走向训练/评估隔离。

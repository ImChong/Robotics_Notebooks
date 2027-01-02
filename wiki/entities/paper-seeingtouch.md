---
type: entity
project_id: seeingtouch
arxiv: "2612.06044"
status: complete
updated: 2027-01-02
tags: [paper, tactile, manipulation, open-source, purdue, texas-am]
project: https://seeingtouch.github.io/
code: https://github.com/ZhangZhiyuanZhang/SeeingTouch
summary: "SeeingTouch 把触觉传感器信号转换为统一接触图，并用夹爪上的 RGB LED 显示给摄像头，以视觉策略执行接触丰富操作。"
original:
  - ../../sources/papers/seeingtouch-arxiv-2612-06044.md
sources:
  - ../../sources/papers/seeingtouch-arxiv-2612-06044.md
  - ../../sources/sites/seeingtouch.md
  - ../../sources/repos/seeingtouch.md
related:
  - ../methods/robot-visual-perception.md
  - ../tasks/loco-manipulation.md
authors:
  - "Zhiyuan Zhang"
  - "Md Rakibul Islam Prince"
  - "Katherine Pesetski"
  - "Davood Soleymanzadeh"
  - "Bihao Zhang"
  - "Jiuzhou Lei"
  - "Yicong Wang"
  - "Parth Yadav"
  - "Adyaa Khera"
  - "Cyrus Chan"
  - "Beiwen Li"
  - "Xiao Liang"
  - "Minghui Zheng"
  - "Yu She"
---

# SeeingTouch：将触觉显示在视野内的接触丰富操作 | SeeingTouch: Grounding Touch in Vision for Contact-Rich Manipulation

> 署名核对（2027-01-02）：[arXiv:2612.06044v1 作者元数据](https://arxiv.org/abs/2612.06044v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义
SeeingTouch 把触觉传感器信号转换为统一接触图，并用夹爪上的 RGB LED 显示给摄像头，以视觉策略执行接触丰富操作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LED | Light-Emitting Diode | 夹爪上的物理显示阵列 |
| WAM | World Action Model | 此版本只在训练时用未来监督 |
| VAE | Variational Autoencoder | 压缩未来触觉的冻结教师 |
| EMA | Exponential Moving Average | 给未来视觉表征提供目标编码器 |

## 为什么重要

接触点通常被夹爪挡住，直接学习多个专用触觉编码器会改变模型分支。这里保留传感器与显示链路，用视觉输入承载接触信号，不需要策略部署时再跑额外的触觉编码网络。

| 项目 | 信息 |
|---|---|
| 机构 | 普渡大学、德克萨斯农工大学、佐治亚大学 |
| 论文 | arXiv:2612.06044v1，2026-12-03 |

## 核心机制

每个传感器先转换到参考传感器的非负接触图，再缩减到 13×9 LED 的固定色标。腕部和前方 RGB 加关节状态输入共享 ResNet-18 与 flow-matching 策略。SeeingTouch-WAM 在训练时用动作与当前状态预测 15 步（0.5 秒）后的视觉潜变量，并与冻结触觉 VAE 对齐；预测器、辅助头和教师部署时不保留。

```mermaid
flowchart LR
  S["触觉原始信号"] --> A["传感器专用适配"]
  A --> L["固定色标的物理 LED"]
  L --> V["摄像头 RGB 与关节状态"]
  V --> P["视觉策略生成动作块"]
  V --> T["仅训练时预测未来视觉表征"]
  A --> F["仅训练时编码未来触觉"]
  T --> D["未来视觉与触觉潜变量对齐"]
  F --> D
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as LeRobot adapter run_episode
  participant B as Robot observation
  participant P as SeeingTouchLeRobotPolicy
  participant M as ResNetFMRuntime
  participant S as SafetyFilter
  R->>B: 取得前方、腕部与关节观测
  R->>P: select_action
  P->>M: make_batch 后取动作
  M-->>P: 缓存动作块中的本步结果
  P-->>R: 动作字典
  R->>S: 检查及限制控制量
  R->>B: 下发通过检查的动作
```

静态核对 `src/seeingtouch/inference/lerobot_adapter.py` 与 `runtime.py`；官方适配器的安全测试覆盖 mock robot，不等同于作者硬件复现。

## 工程实践

- 跨传感器时先校准无接触基线、范围和方向。接触图不是牛顿或精确接触压力；零样本指策略不微调，不表示免传感器适配。
- 策略在 30 Hz 下预测 50 步、先执行 30 步后重规划；论文 8 ms 左右是 GPU 的动作块推理时间，不含摄像与执行耗时。
- 保持 LED 在视野内，验证遮挡与照明；公开代码可离线评估，真机适配不代替控制器与机械安全验收。

## 评测与对比

- 1,400 次真机试验合计包括六任务主表 840、跨传感器 480 和控制项 80，不是单一模型独立运行次数。
- 六任务平均：SeeingTouch 52.5%，SeeingTouch-WAM 68.3%（95% CI 60.8–75.0），AnyTouch2 49.2%；相应部署参数量 14.9M 对比 102.6M。
- **齿轮装配（表 II）：** 纯视觉 8/20，基础 SeeingTouch 15/20，SeeingTouch-WAM 17/20。三者部署策略均为 14.9M；68.3% 是 WAM 变体的六任务平均，不是齿轮装配成功率。
- **速度（表 I）：** RTX 5090 上按齿轮检查点计，基础版约 8.1 ms/动作块，WAM 约 8.0 ms；不含从触觉测量、LED 刷新、相机曝光到电机执行的端到端延迟。输入是 30 Hz 相机，策略预测 50 步并执行前 30 步再重规划；论文没有单独扫描相机帧率与灯阵分辨率，无法据此判定谁先成为高频瓶颈。
- Gear 与 Peg 两任务、GelSight Mini 和 FlexiTac 两种未见传感器上，WAM 变体不微调策略得 65.0%，触觉编码器对照 7.5–21.3%。

## 结论

可见的接触信号与训练期未来对齐可提升本实验中的视觉策略，不需要在部署图中保留世界模型。

- 区分视觉策略大小与触觉显示硬件成本。
- 把传感器适配、策略冻结和试验任务数一同汇报。
- 单独检验单任务退化，例如 USB 并非 WAM 优势。

## 局限与风险

物理显示与数字替代对照未能单独隔离因果贡献，非配对比较统计仍不确定。实验是一种臂和夹爪配置，跨传感器仅在两个任务验证。

## 关联页面

- [机器人视觉感知](../methods/robot-visual-perception.md)
- [移动操作](../tasks/loco-manipulation.md)

## 参考来源

- [论文原文归档](../../sources/papers/seeingtouch-arxiv-2612-06044.md)
- [作者项目归档](../../sources/sites/seeingtouch.md)
- [源码归档](../../sources/repos/seeingtouch.md)

## 推荐继续阅读

- [SeeingTouch 项目演示与汇总表](https://seeingtouch.github.io/)：先核对跨传感器任务和训练传感器区别。

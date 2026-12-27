---
type: entity
project_id: drivor
title: DrivoR
arxiv: "2601.05083"
project: https://valeoai.github.io/driving-on-registers/
code: https://github.com/valeoai/DrivoR
weights: https://github.com/valeoai/DrivoR/releases
tags: [paper, autonomous-driving, trajectory, vision-transformer, token-compression, planning, evaluation]
status: complete
updated: 2026-12-26
summary: "Valeo.ai CVPR 2026 端到端驾驶规划：四相机当前图像与11D ego状态，经DINOv2每相机16个register得到64场景tokens，独立生成64候选4秒轨迹与六项评分；公开代码/7个checkpoint，报告NAVSIM与零样本HUGSIM仿真而非真车部署。"
original: ../../sources/papers/drivor_arxiv_2601_05083.md
sources:
  - ../../sources/papers/drivor_arxiv_2601_05083.md
  - ../../sources/repos/drivor.md
  - ../../sources/sites/drivor.md
related:
  - ./paper-dinov2.md
  - ./paper-diffusiondrive.md
  - ./paper-dave2-end-to-end-driving.md
  - ./paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md
  - ../methods/trajectory-optimization.md
  - ../methods/robot-simulation-integration.md
---

# DrivoR：Driving on Registers（基于紧凑视觉 token 的端到端驾驶规划）

## 一句话定义

Valeo.ai（CVPR 2026）把四路相机的视觉特征压缩到64个可学习场景 token，以两个分开的 Transformer decoder 生成候选轨迹与评分，最后选出单条未来轨迹，而非直接控制油门或转向电机。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| E2E | End-to-End | 原始相机和本体到轨迹的学习映射 |
| ViT | Vision Transformer | 视觉特征 encoder |
| LoRA | Low-Rank Adaptation | 低秩微调 |
| WTA | Winner-Takes-All | 最接近示范的候选获得回归监督 |
| PDMS | Predictive Driver Model Score | NAVSIM-v1规划质量代理指标 |
| EPDMS | Extended PDMS | NAVSIM-v2扩展指标 |
| BEV | Bird's-Eye View | 鸟瞰空间表征，本方法默认不显式构建 |

## 为什么重要

图像 token 数量多而候选轨迹也多时，交叉注意力耗时。不同视角未必同等重要，训练可学习的 register 承载与规划相关信息，再对已经生成的**实际数值轨迹**独立评分。对机器人也有一般意义：不要让生成候选与评价候选的潜变量泄漏绑在一起；同时要独立验证感知压缩是否保留关键小物体和接触事实。

## 核心原理

```mermaid
flowchart TD
    C["4路最新 RGB"] --> V["共享DINOv2 ViT-S LoRA"]
    V --> R["各16 registers，合并64 scene tokens"]
    E["11D 自车状态"] --> Q["64 learned trajectory queries"]
    R --> T["四层轨迹 decoder"]
    Q --> T
    T --> A["64条，8个局部SE2姿态"]
    A --> D["detach + MLP重新嵌入"]
    D --> S["四层独立 scorer decoder"]
    R --> S
    S --> P["六项分数 logits + 可调聚合"]
    P --> M["argmax"]
    A --> M
    M --> O["单条4秒轨迹"]
```

### 输入输出索引（官方默认配置）

| 项 | 形式 |
|---|---|
| 相机 | 当前时刻前、后、左前、右前4图；源代码顺序 f0,b0,l0,r0，1148×672 RGB，ImageNet归一化 |
| ego 0:3 | 局部SE2 pose x,y,yaw；不是世界GPS |
| ego 3:5 | 自车速度分量 |
| ego 5:7 | 加速度分量 |
| ego 7:11 | 四维离散驾驶指令 |
| 特征 | B×4×3×672×1148；11D状态默认只用最近一帧；4×16个视觉token降到B×64×256 |
| 输出 | B×64×8×3 proposals，8个未来时刻0.5–4.0s (x,y,heading)，局部自车坐标系；评分选 B×8×3 |
| 频率 | 0.5s轨迹采样间隔不代表模型2Hz，也不代表执行器控制频率 |

模型支持可选历史或 LiDAR，但默认配置关闭。初始与每个decoder层都可解码 proposals，默认使用最后一组候选。视觉压缩64 token与不压缩约16k相比约250倍；不是整个模型加速250倍。

生成损失 WTA 最小 L1 距离；训练额外更远目标可鼓励进度，但对 OOD 谨慎驾驶有负效应。轨迹分支接收来自人类演示的回归梯度，评分分支使用标注轨迹oracle分数监督六个子项（碰撞、可行驶区域、方向、TTC、进度、舒适），模型共享encoder但 detach 阻断评分到生成。论文公式中同一候选多目标合并min，公开实现分别对两种目标取min再相加，不强称完全一致。

## 工程实践（实际代码）

```mermaid
sequenceDiagram
    participant N as NAVSIM AgentInput
    participant F as DrivoRFeatureBuilder
    participant M as DrivoRModel
    participant S as Scorer
    N->>F: current cameras and ego history
    F->>M: normalized image, ego_status
    M->>M: encode registers and ego, decode proposals
    M->>S: detached trajectory embeddings and scene context
    S-->>M: six logits
    M->>M: log-space aggregate and argmax
    M-->>N: selected local trajectory
    Note over M,S: Training uses metric cache oracle, not inference
```

原始代码：[固定仓库](https://github.com/valeoai/DrivoR/tree/fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a/navsim/agents/drivoR) 与 [配置](https://github.com/valeoai/DrivoR/blob/fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a/navsim/planning/script/config/common/agent/drivoR.yaml)。默认单个query一次解码24个数，图像共享ViT-S，LoRA q/v rank32；评分重嵌入后交叉注意力并加ego token。训练 oracle 使用 metric cache/地图/非反应交通参与者模拟40个0.1秒点；无显式BEV监督不等于无地图标注或自监督。实际log评分是乘积的对数和加权行为和的对数；归一化常数不改变同场景argmax；sigmoid分数不是可证明安全约束。

官方 7个权重（约305.5MB/个，训练checkpoint，不代表运行显存）、Nav1训练和评估、Nav2独立仓中复制接口与重缓存。依赖外部数据、DINO预训练、PyTorch2.1/CUDA12.1、nuPlan。未运行完整环境。README 提示 Nav2 不能直接使用 Nav1 评测入口；有指标问题要求 NumPy1.26.4 和最新官方 Navsim2 缓存。

## 评测与结果

| 模型训练设置 | NAVSIM-v1 PDMS | NAVSIM-v2 EPDMS（修正后） |
|---|---:|---:|
| 85k train | 93.1 | 48.3 |
| 103k trainval | 93.7 | — |
| +65k SimScale | 94.0 | 52.3 |
| +134k SimScale | 94.6 | 54.6 |

Nav1最终25epoch trainval，Nav2最终10epoch train；合成数据版本30epochs。人类GT的94.8是PDMS，不是实车成功率。Nav2 warmup 与 navhard存在交集，作者报告基准团队批准warmup做验证；v2 bug fix 前基础模型45.3，修正后48.3，不混合排名。65k Nav2 README表一处52.2，原论文与发布权重名52.3。后续 TOAD 56.3 不计为 DrivoR 本文。

HUGSIM 345场景零样本闭环仿真（NAVSIM-v1训练，不微调）：RC49.8、HD-Score35.7。作者修复舒适指标加速度及控制器heading计算后对旧基线重评；不是实际道路成功率。

A100 batch1 预热3次、10次均值，41M参数、351GFLOPs、0.5GB peak，110ms forward（107ms图像＋3ms剩余），对照 GTRS-D ViT-L 321M/1730GFLOPs/1.6GB/400ms；不同分辨率和相机数量、FVCore未统计SDPA。单次110ms不是车辆闭环状态到执行延迟。

| navval消融 | PDMS |
|---|---:|
| 随机 / ImageNet21k / DINOv2初始化 | 70.1 / 87.5 / 90.0 |
| 16k tokens 不压缩 / 平均池 / 注册token | 90.2 / 89.7 / 90.0 |
| 1 / 64 /128候选 | 80.1 / 90.0 / 90.0 |
| 单分支 / 双分支未解耦 / 双分支解耦 | 84.7 / 86.8 / 90.0 |
| 单最终评分 / 六子分数 | 88.2 / 90.0 |
| 逐姿态token / 单token轨迹 | 83.9 / 90.0 |

## 对比与选型

- DAVE-2 直接图像到方向盘输出；DrivoR 产生多候选姿态并选轨迹，需要另一个控制器。
- DiffusionDrive 通过截断扩散生成候选；DrivoR 单次Transformer生成并以独立六项评价选择。二者测试协议与训练资源不同。
- NAVSIM 是数据驱动非反应或伪闭环评价；HUGSIM 为重建三维环境的闭环仿真，两者均不是道路验证。

## 结论

最值得机器人借鉴的不是驾驶指标，而是可学习视角压缩、候选的解耦评价与版本化仿真验证。实际应用必须验证遮挡、时延、候选覆盖和错误恢复，不以代理分数代替安全。

## 局限与风险

- 仅当前图像；附I视觉模糊转弯不足、可能方向错误的例子，表明缺历史时序的风险；摄像头register崩塌不能保证遗漏视角安全。
- 预测评分是近似oracle，不能证明无碰撞或路规符合；无真车功能安全测试，不能直接部署到公路。
- 默认推理输入不含显式地图，训练oracle仍依赖标注。论文、README和源码在多目标损失以及评测版本上有细节差异；独立数据资源与许可需另核对。

## 关联页面

- [DINOv2](paper-dinov2.md) — 预训练视觉骨干。
- [DiffusionDrive](paper-diffusiondrive.md) — 多模态规划对照。
- [DAVE-2](paper-dave2-end-to-end-driving.md) — 直接视觉控制与规划层区别。
- [NAVSIM](paper-rcl-ref-e25271fa6f028e5611cf-navsim-data-driven-non-reactive-autonomous-vehic.md) — 驾驶评测协议。
- 对照非反应式评分、闭环仿真与真机评测各自能支持的结论。 [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [Robot Simulation Integration](../methods/robot-simulation-integration.md) — 非反应式评测和闭环驾驶仿真均需要显式仿真接口。
- [Trajectory Optimization](../methods/trajectory-optimization.md) — 轨迹生成和评价。

## 参考来源

- [原论文 v2 精读](../../sources/papers/drivor_arxiv_2601_05083.md)
- [官方仓库与权重](../../sources/repos/drivor.md)
- [项目页归档](../../sources/sites/drivor.md)

## 推荐继续阅读

- [原文](https://arxiv.org/abs/2601.05083)
- [代码与权重](https://github.com/valeoai/DrivoR)
- [官方项目](https://valeoai.github.io/driving-on-registers/)

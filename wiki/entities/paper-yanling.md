---
type: entity
project_id: yanling-contact-centric-humanoid
arxiv: "2612.41243"
project: https://forgeai-robotics.github.io/YanLing/
code: https://github.com/ForgeAI-Robotics/YanLing
tags: [paper, humanoid, loco-manipulation, contact, retargeting, world-models, reinforcement-learning, g1]
status: complete
updated: 2026-12-26
original:
  - ../../sources/papers/yanling_arxiv_2612_41243.md
sources:
  - ../../sources/papers/yanling_arxiv_2612_41243.md
  - ../../sources/repos/yanling.md
  - ../../sources/sites/yanling.md
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/model-based-rl.md
  - ../tasks/loco-manipulation.md
  - ./paper-supermimic.md
  - ./paper-chord-contact-wrench-dexterous-manipulation.md
  - ./paper-hrl-stack-05-humanx.md
summary: "YanLing用移动表面局部接触锚点及时间窗把视频示范转换为G1+O6参考、增强和自由基座电机验证，扩展SuperMimic用实测对象反馈。400布局325通过独立仿真回放；4cm踏板扰动98%对21.6%；真机三任务6/10、4/10、7/10。Apache2源码，缺私有缓存、权重、部署包。"
---

# YanLing：以接触为中心的人形全身技能学习

[论文](https://arxiv.org/abs/2612.41243) · [项目主页](https://forgeai-robotics.github.io/YanLing/) · [代码](https://github.com/ForgeAI-Robotics/YanLing)

| 项目 | 信息 |
|---|---|
| 作者 | Minghua Liu、Bingqing Zhao、Han Yu、Yuchen Huang、Yifan Wang、Ling Tak Chung、Jintao Xu、Xinzhou Wang |
| 机构 | ForgeAI、UCAS、KIT、BIT、USTB、HIT、UCL（项目页列出） |
| 本体 | Unitree G1 29 body motors + O6 左右各6独立驱动、共41电机目标 |
| 开源 | Apache-2.0 自有源码；缺私有重建缓存、原视频、机器人网格、权重、真机部署包 |

## 一句话定义

将人类示范中的手、脚与物体接触记录成随物体运动的局部锚点及活动时间窗，围绕它改编全身轨迹、验收电机示范，再训练能根据实测物体运动修正参考动作的控制器。

## 英文缩写速查

| 缩写 | 全称 | 中文 |
|---|---|---|
| ZMP | Zero Moment Point | 零力矩点 |
| IK | Inverse Kinematics | 逆运动学 |
| BPTT | Backpropagation Through Time | 时间反向传播 |
| PPO | Proximal Policy Optimization | 近端策略优化 |
| IPPE | Infinitesimal Plane-based Pose Estimation | 平面位姿估计 |

## 为什么重要

轨迹相似不代表完成交互。若门铰链未转到预期角度，按照固定手部轨迹释放可能失败；若携带物体时增添走步，接触需从原始第0帧延长而不是普通整体平移。通过移动接触表面及真实反馈把参考运动与对象结果区分。

## 核心原理

1. Text2Video：由指令检索、生成RGB或4D结构化交互；原始RGB重新估计人体/手/物体，结构化动画保留下游原生tracks。GVHMR、ViPE、Dyn-HaMR等依条件使用，遮挡肢体只受kinematic/接触/支撑约束而非测量。
2. Video2Sim：接触记录包含 effector、object link、时间窗、局部锚点、confidence；世界点为 link rotation×anchor+translation。UMR初始化G1，O6独立驱动传播到从动关节；局部最小间隙、贯穿惩罚、ZMP/capture-point筛查。用摩擦锥非负wrench最小化归一化load deficit排序，几何近不代表可承担重量。
3. DataAugment：添加approach时保持reference后缀，普通事件时间加prefix，已有抓取从0延长；布局变更后重拟站姿手腕手指。未通过几何、支撑或事件门槛则拒绝；参考、无外支撑电机示范和成对正常/恢复示范分别验收。
4. 论文 actor：BONES-SEED SuperMimic初始化，10帧机器人历史/10帧参考预览，新增对象及手指输入列初始化为0。踏板10维场景：中心3、朝向cos/sin2、两铰链角2、踏板接触点3；投纸额外纸中心3，合计13维。踏板29目标、投纸29+12目标，50Hz，右手参考释放窗口后6 tick渐入修正。联合robot/object状态8步训练预测、32步想象梯度，执行时直接actor，无需在线世界模型展开。论文恢复branch冻结tracker，与改编actor区分。

```mermaid
flowchart LR
    A["语言或人类示范"] --> B["检索、RGB或4D"]
    B --> C["人体、物体与移动接触锚点"]
    C --> D["G1+O6重定向及接触支撑检查"]
    D --> E["保持接触的approach与布局变体"]
    E --> F["自由基座电机回放验收"]
    F --> G["联合对象动力学及policy训练"]
    G --> H["测量本体、对象与参考预览"]
    H --> I["直接actor 50Hz电机目标"]
```

## 评测与基线对比

| 条件 | 作者报告 |
|---|---|
| GRAB 181 clips/47物体/8人 | guided replay153/181（84.5%）；GMR137、GRAIL145，配对p=.001/.152；共同可行169仅+4/+3 |
| 同候选排序 | 首次33→43，全部94不变；排序改善早期搜索，不增加全集覆盖 |
| 400布局（4源clip） | 初始379无碰撞，直接参考14、迁移命令50、接触搜索206、完整325；独立MuJoCo自由基座41目标50Hz、10子步，325无跌倒 |
| bin位移4cm超2.5cm训练 | 配对204：峰值>1rad 200/204=98.0% vs44/204=21.6%，四方向50/51 vs2/51；低阈值0.65rad差距小 |
| 51投纸训练/选择reference | 选tick22500 joint35/51；独立固定预算24k仅3/51，另一路续训最终27/51；不能作未见泛化 |
| 阻住盖子 | interlock关51/51开手，开启0/51；自由盖50/51；实测延迟回放 joint35→31/51 |
| 真机G1 | 冰箱门6/10、拿罐4/10、投纸7/10；每任务独立起始，每次需无辅助稳态结束 |

模型8步 (160ms) 活跃铰链153 windows误差0.0048 vs保持当前角0.3644rad；不是策略成功率。作者物理实验没有逐次checkpoint IDs；示范片段不属于计分试验。外部相机 marker定位和独立时间戳：19.95ms控制间隔中位，踏板/盖角median age178/189ms、p95 457/546ms；箱位置median391ms、p95 4240ms。514回调504至少复用一个测量。50Hz控制不代表感知新鲜度。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant R as Reference and contact data
    participant A as DataAugment
    participant M as Motor replay
    participant B as Verified bank
    participant J as Native JointTraining
    participant W as World model
    R->>A: fit and check prefix events
    A->>M: candidate 41 targets
    M->>B: independent replay and audit
    B->>J: verified normal and recovery pairs
    loop collection and training
        J->>M: frozen prior plus bounded residual
        M-->>J: measured robot and object transitions
        J->>W: fit eight-step replay
        J->>W: 32-step differentiable imagination
        W-->>J: gradient and predicted reward
    end
```

## 工程实践

公开 native/recovery 是冻结BONES tracker、117 proprio/previous command + scene + 内部41 nominal targets、最大残差0.07rad的另一路实现，不等同于论文改编actor。其 joint.py dynamics 实际8步采用分块smooth L1，不等同论文公式 L2+BCE终止头；先核对实现分支、任务/权重与观测接口。两步weld/no-slip在特定paper/jug模拟中是模型假设，不能当真实物体动力学。官方旧compact与native不同；自有代码Apache2，Upstream UMR 0.1.0 wheel不随仓库分发。仅chair配对pilot有专用profile且经私有cache验证，pedal/jug需已存在银行。

从实际官方 DataAugment/verification.py 的 check_events 提取原函数离线运行5/5合成用例通过；检测时序、非法support及缺接触，但初始hold既可接受延长也接受整体延迟，调用者仍需正确选择接触保护。未运行GPU训练、MuJoCo replay、实际G1或读取私有视频。

## 局限与风险

公开源码不随原作者权重、原始视频、私有校准、机器人资产和部署包；第三方模型条款分开。真实计分硬件checkpoint未知，另一个硬件展示有系绳且return timeout触发恢复，不代表全部技能端到端同一新policy。实验中只验证若干对象/低范围扰动，不能推断任意文字指令泛化。释放interlock是额外规则，不是policy自主安全证明，传感器陈旧及不确定时需实机安全监督。

## 结论

优先复现CPU接触保持和同参考后缀验证；按数据可得性选电机回放与对象反馈测试，分别记录动作时钟、观测age、配对成功率和真机失败。该工作启发G1动作跟踪需要对象状态闭环，不只追求关键点误差。

## 参考来源

- [正文与附录归档](../../sources/papers/yanling_arxiv_2612_41243.md)
- [官方源码核验](../../sources/repos/yanling.md)
- [项目及真机证据](../../sources/sites/yanling.md)

## 关联页面

- [运动重定向](../methods/robot-motion-retargeting-workflow.md)
- [基于模型的RL](../methods/model-based-rl.md)
- [全身移动操作](../tasks/loco-manipulation.md)
- [SuperMimic](./paper-supermimic.md)
- [CHORD](./paper-chord-contact-wrench-dexterous-manipulation.md)
- [HumanX](./paper-hrl-stack-05-humanx.md)
- [运动重定向路线](../../roadmap/depth-motion-retargeting.md)

## 推荐继续阅读

- [官方 native 训练](https://github.com/ForgeAI-Robotics/YanLing/blob/main/doc/native-policy.md)
- [发布边界](https://github.com/ForgeAI-Robotics/YanLing/blob/main/doc/release.md)

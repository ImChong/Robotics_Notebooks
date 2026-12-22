---
type: entity
project_id: shadowmimic
arxiv: "2612.29589"
venue: arXiv
tags: [paper, humanoid, motion-tracking, sim2real, system-identification, casia, ucas, bit]
status: complete
updated: 2026-12-22
summary: "用同一冻结本体动力学预测器做在线时延补偿和离线执行器辨识；补偿关节响应，不等于识别地面摩擦。"
original:
  - ../../sources/papers/shadowmimic_arxiv_2612_29589.md
sources:
  - ../../sources/papers/shadowmimic_arxiv_2612_29589.md
related:
  - ../methods/joint-actuator-parameter-identification.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/actuator-network.md
  - ./paper-wmsysid.md
---

# ShadowMimic：用冻结本体动力学做动作跟踪与硬件适应｜ShadowMimic: Frozen Proprioceptive Dynamics for Humanoid Motion Tracking and Structured Hardware Adaptation

## 一句话定义

把名义机体的短时关节响应学成一个冻结预测器：运行中用它补执行延迟，维护时用机载日志估计异常响应，再回仿真离线更新跟踪策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| IMU | Inertial Measurement Unit | 提供角速度与姿态估计所需的惯性观测 |
| PD | Proportional–Derivative | 关节位置伺服；方法在目标角与测量角之差上表示执行误差 |
| R2S | Real-to-Sim | 把从真机日志拟合的等效效应注入仿真 |
| SHAC | Short-Horizon Actor-Critic | 在短时动力学预测中训练策略；本文另给 critic 显式误差特征 |
| MPKPE | Mean Per-Keypoint Position Error | 论文用来衡量身体关键部位跟踪误差的指标 |

## 为什么重要

执行命令晚到、腿部响应变弱和鞋底打滑，都会让机器人跟不上参考动作，但处理方式不同。本文最有用的证据是：**把预测误差拟合得更小，不等于闭环动作更容易完成**。判定某种执行器近似能不能用于后训练，不能只报一步 RMSE。

## 核心信息

| 项 | 内容 |
|---|---|
| 原文 | [arXiv v1](https://arxiv.org/abs/2612.29589v1) · [PDF](https://arxiv.org/pdf/2612.29589v1) · [HTML](https://arxiv.org/html/2612.29589v1)，2026-12-17 提交 |
| 作者 | Fangcheng Jin、Yuqi Wang、Xiaoze Yuan、Guodong Yang、Zhengtao Zhang、En Li、Xinran Yu、Hongzheng Sun、Xiaolong Hui、Tianbo Yang、Boqian Liu |
| 机构 | 中国科学院自动化研究所；中国科学院大学人工智能学院；Beijing Zhongke Huiling Robot Technology Co., Ltd.；北京理工大学 |
| 验证平台 | mjlab / MuJoCo-Warp、CPU MuJoCo、Unitree G1（控制 21 个关节）；第二种 21 自由度本体需单独训练 |

## 核心原理

1. **Stage I：训练名义跟踪器。** 仿真专用世界模型 Fξ 按左右脚的四种接触组合预测下一状态，并经可微正运动学构建关键部位；它不吃运动参考，却可用仿真特权状态。策略另读机载本体观测及参考动作，输出 21 维归一化关节目标，再转成目标角。特权状态不随策略部署。
2. **Stage II：冻结预测器，在线补延迟。** 独立拟合仅使用本体观测的名义响应模型 F₀，冻结 F₀ 和原策略。F₀ 读当前本体数据、前三帧历史及相对 PD 偏差；GRU 用预测和实测的偏差及两步预测输出有界目标角修正。执行间隔是 20 ms，不做在线权重更新。
3. **Stage III：复用 F₀，离线辨识与重训。** 将日志中的关节目标和实测响应配对，拟合含滞后及关节增益、偏置、阻尼、摩擦、死区等项的等效映射。辨识阶段不跑模拟器；后续仍须在仿真中重训。新旧两组动力学混合时，将组别位提供给训练期世界模型与 critic，不给部署策略。

论文式（2）的 44 维是 **F₀ 所用传感器切片**，不是策略的全部输入：

| 零基索引 | 信号 |
|---|---|
| 0–2 | 机体 IMU 角速度乘 0.25 |
| 3–5 | 机体坐标系下投影重力 |
| 6–26 | 21 个关节相对默认姿态的角度差 |
| 27–43 | 17 个关节速度乘 0.05，排除 4 个并联踝速度通道 |

原文没有给出每个关节的完整名称与索引表。策略另外读 104 维步特征、8 帧本体历史和 10 个未来参考词元；不能把 44 维直接当策略接口。

```mermaid
flowchart TD
  A["仿真状态与接触"] --> B["训练模型 Fξ 与名义策略"]
  C["名义仿真本体轨迹"] --> D["单独拟合并冻结 F₀"]
  B --> N["冻结的名义策略"]
  E["当前本体与参考动作"] --> N
  N --> F["名义关节目标"]
  D --> G["预测响应与实测比较"]
  F --> G
  G --> H["GRU 在线有界修正"]
  H --> I["下发关节位置目标"]
  J["短段机载目标与本体日志"] --> K["离线辨识等效执行器"]
  D --> K
  K --> L["回仿真混合名义与辨识域"]
  L --> M["离线重训并重新验证策略"]
```

## 评测结果

| 原文条件 | 结果与边界 |
|---|---|
| 仿真注入 40 ms 延迟（§III-A） | Stage I 完成率 88.9%，加 Stage II 为 92.7% ± 0.6%；不是常态真机增益。 |
| 仿真右腿等效老化（表 III） | MLP-256 一步关节误差 17.6 mrad，低于结构化映射的 19.5 mrad；闭环完成率却是 50.7% 对 72.0%。 |
| 仿真低摩擦（表 IV） | 86.0% → 85.7%，差值置信区间覆盖零。胸部惯量变化能恢复 81% 的相对 Oracle 完成率缺口，但只恢复 22% 的支撑滑移缺口。 |
| G1 前胸 4.5 kg（表 VI） | 不含被测动作的 36.7 秒舞蹈与站立日志用于辨识。保护条件下定点动作从名义策略 3/4 到混合重训 4/4，同一权重卸载后 5/5。负重行走曾触发保护停止，未证明适应后负重行走可用。 |
| G1 右腿软件降增益（表 VI） | 四组交替试验中，原策略 2/4，Stage III 4/4；共同的前 156 帧关节 RMSE 由 0.301 降到 0.240 rad。不是自然磨损的寿命验证。 |

## 与其他工作对比

- **与 [WMsysID](paper-wmsysid.md)：** WMsysID 用世界模型估计动态条件并用于自适应控制；ShadowMimic 明确把快速有界补偿与离线策略重训分开。二者的硬件与评测不相同，不能直接按指标排序。
- **与 [执行器网络](../methods/actuator-network.md)：** 关节响应也可以用自由度较高的神经残差表达。本文的同日志对照支持在所测两种仿真条件下优先看结构化映射的闭环表现，并不说明增益模型在所有工况都更好。
- **与 SHADOW：** SHADOW 研究地形与接触梯度下的感知控制；ShadowMimic 的重点是机载本体响应、时延和硬件适应。这是不同论文。

## 结论

**把 ShadowMimic 读成两种维护频率：运行中补短时延迟，离线重训应对持续偏差。**

- 0.7 秒是作者报告的 GPU 辨识计算时间，后训练另需约 20 分钟；不是换策略或恢复上线所需的总时间。
- 结构化参数是日志工况下的等效量；负载可被吸收到增益或偏置里，不代表已测出真实载荷、质心或零件磨损。
- 16 步预测排序在所测执行器老化上有帮助，在胸部负载条件下不可靠；逐项以留出闭环验证决策。
- 适应性验收同时保留健康工况回归、终止次数、同长度误差和支撑滑移。能完成动作不能替代接触质量指标。

## 工程实践

若接入平台 SDK，建议分开记录控制时钟、目标发送时间、编码器和 IMU 时间戳，并保存裁剪后的目标值。用同一初始快照做回放辨识与跨条件回归；把更新、复测和回退放在离线维护阶段。论文建模的内层 PD 是 500 Hz，G1 实验的策略周期是 50 Hz，独立软件监视是 200 Hz；三者不是同一个频率，不据此推断电机固件时钟。

## 局限与风险

作者报告的负载结论限于一台 G1 的少量定点动作试验；其他本体需要单独训练。未找到可核验的官方项目页、源码或权重。原文提及第二本体的补充视频，但未给出可核验公开入口。**源码运行时序图不适用**；上图是根据论文绘制的方法流程，不代表代码调用栈。

## 关联页面

- [关节执行器参数辨识](../methods/joint-actuator-parameter-identification.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [执行器网络](../methods/actuator-network.md)
- [WMsysID](paper-wmsysid.md)

## 参考来源

- [ShadowMimic 原文归档](../../sources/papers/shadowmimic_arxiv_2612_29589.md)

## 推荐继续阅读

- [论文 §II–IV](https://arxiv.org/html/2612.29589v1#S2)：先看观测/控制接口，再对照表 III 的预测排序与表 VI 的真机完成口径。

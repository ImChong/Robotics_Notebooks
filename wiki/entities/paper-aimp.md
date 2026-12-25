---
type: entity
project_id: aimp-adaptive-imitated-motion-primitives
tags: [paper, humanoid, locomotion, reinforcement-learning, motion-prior, terrain-adaptation, sim2real]
status: complete
updated: 2026-12-25
arxiv: "2612.39146"
project: https://tohoku-neurobotics.github.io/aimp
original:
  - ../../sources/papers/aimp_arxiv_2612_39146.md
  - ../../sources/sites/aimp-project.md
related:
  - ./paper-walk-like-this-stylized-locomotion.md
  - ./paper-explicit-stair-geometry-humanoid-locomotion.md
  - ../tasks/humanoid-locomotion.md
  - ../tasks/stair-obstacle-perceptive-locomotion.md
summary: "AI-MP 从12段共43秒的平地单速度循环动作学习可变播放率和关节残差，适应速度与地形；G1真机七风格楼梯41/42跨越成功。"
---

# AI-MP：自适应模仿运动基元

**原文：** [arXiv:2612.39146v1](https://arxiv.org/abs/2612.39146) · [东北大学官方项目页](https://tohoku-neurobotics.github.io/aimp)，2026-12-23 预印本。

## 一句话定义

用一段被重定向到 G1 的循环片段代表每种风格，PPO 策略同时调节播放节奏和关节角残差，适应速度、转向与地形，而非事先采集全部速度和地形的参考。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| AI-MP | Adaptive Imitated Motion Primitives | 自适应模仿运动基元 |
| PPO | Proximal Policy Optimization | 近端策略优化 |
| NVE | Normalized Velocity Error | 归一化速度误差 |
| CoT | Cost of Transport | 单位重量距离机械功 |
| DLIO | Direct LiDAR-Inertial Odometry | 直接激光惯性里程计 |

## 为什么重要

12 种风格的原始片段共 43 秒（0.9–8.4s/段、1–6 个 stride）；都只演示平地单速度直行，不含切换和转弯。传统 fixed-rate imitation 只能通过改变步幅来加速；AI-MP 无专用风格奖励或判别器、无额外训练阶段，同时学习 cadence 和 stride length。少动作数据不是少仿真交互。

## 流程总览

```mermaid
flowchart TD
    C["速度与风格指令"] --> A["PPO actor"]
    O["本体感知 / 上一步动作"] --> A
    L["地形高程采样"] --> E["MLP 128维地形特征"]
    E --> A
    P["循环基元：相位、频率、关节偏差"] --> A
    A --> F["频率增量 Δf"]
    F --> P
    P --> Q["基元关节参考"]
    A --> D["23维关节残差"]
    Q --> J["关节目标"]
    D --> J
    J --> K["PD / 机器人"]
    K --> O
```

## 核心机制

23 关节、24 维动作；频率状态 f_t=clip(f_(t−1)+Δf,−5,5)，播放速率 λ=1/(1+f/10)∈[0.67,2]，相位按 (φ+λΔt/Tc) mod 1 前进。关节目标 qtarget=qprim+Δq，切换风格时以旧参考腿关节匹配新片段起点、25 步（0.42s）线性融合；零速度输出站姿并同样融合。Actor 输入基座速度、IMU 重力投影、关节角/速度、前动作、速度、one-hot 风格、相位 sin/cos、f 及关节偏差；critic 另见无噪声特权状态、接触/力矩等。

平地和地形版是各自训练的两个策略，每个覆盖 12 风格。地形版额外输入朝向对齐 1.6×1.0m 0.05m 网格的 693 个高程点，MLP [512,256]→128 维；训练时 0.03m 高程噪声。模仿权重由平地 15 降至地形 6，移除固定基座高度和竖直速度项、增加撞阶/边缘落脚惩罚；Δf 奖励只罚变化，不指定播放率。Actor/critic [512,256,128] ELU，Isaac Lab 8192 并行环境、20,000 PPO iterations；仿真物理 240 Hz/控制 60 Hz，训练命令平地 0.5–2.0 倍各自 nominal speed、地形 0.5–1.0m/s；不等同于真机通信时延。

## 评测

仿真默认每条件固定种子 256 个 15s 回合，无噪声/推扰/域随机化；除成功率外指标从 5s 至跌倒或回合结束。Top speed 为各风格成功率≥90% 时的最高实测速度再跨风格均值；MPJPE 按 DTW 对齐十个骨盆相对关键点，CoT 机械功含绝对关节功率，不是电池能耗。

| 平地（表 III） | AI-MP | DeepMimic | 固定频率 AI-MP |
|---|---:|---:|---:|
| 平均/最差成功 | 99.9/98.0% | 99.6/89.5% | 97.6/9.8% |
| 最高速度（倍 nominal） | 1.89 | 1.42 | 1.37 |
| 高于 nominal 的 NVE | 4.4% | 19.8% | 22.5% |
| MPJPE | 41.4mm | 46.8mm | 47.5mm |

去掉关节残差只调频或开环，分别只存活 0.88 和 0.84s，残差是平衡控制必要部分。8 字轨迹仿真半径 10m、10min，106 次风格切换，768m 无跌倒，均偏 0.16m（最大 0.80m）；不是重复真机统计。平地 Normal Walk 的最低 CoT 0.482@0.97m/s，与 Run 的 0.724@1.6m/s 对照。

地形策略在 1m/s 命令、0.18m 踢面/0.30m 踏面的楼梯：99.8%（最差 98.8%），DeepMimic 98.2%、无参考端到端 96.9%、blind AI-MP 81.7%；速度 NVE 32.9% 高于两对照 20.0/20.6%；由平地 λ1.08/stride factor0.91 到楼梯 λ1.39/0.52，即快节奏短步。匹配速度时 CoT 较端到端低 42–50%（平地）、18–33%（楼梯），较 DeepMimic 低 28–37%/19–29%。

## 工程实践：真机边界

G1 使用机载 LiDAR、DLIO 位姿与在线高程地图。户外五级 0.15m 踢面/0.45m 踏面、0.4m/s 命令、七个风格各三上三下：21/21 上楼、20/21 下楼，41/42（Wilson 95% CI 0.88–1.00）；Frankenstein 下楼航向漂约35°后向后跌倒。Jog/Run/Happy 因腾空阶段安全问题不测，Strut/Angry 因近似其他风格不测。速度 NVE 接近段11.6%、上楼20.1%、下楼17.3%；除成功率外指标不计失败回合。Table VI 每次跨越匹配自身风格参考的误差最低，风格平均差距 9–79 mm；并非对所有 12 风格或任意楼梯的真机验证。

真机 λ 接近段1.22、上楼1.06、下楼1.13，不是仿真高速时的上楼增频结论。下楼成功的20次中10次跳过一踏面。0.3m 箱子、草地、碎石、坡面、0.7m/s 命令上楼及切风格为定性展示。

## 常见误区与局限

- 只适合周期运动，新增风格要重新训练；未覆盖坐下等有限相位动作，也没有自动上下文选风格。
- 真机依赖 odometry/高程图；地形边缘模糊、夸张摆腿弧、跳阶及速度折损仍是问题。不得把仿真 99.8% 当真机成功率。
- 截至 2026-12-25 官网只列论文、演示与视频，无训练/部署代码、模型权重或原始 12 片段下载链接；未独立复现。

## 与其他方法对比

相比固定时序 DeepMimic，AI-MP 通过播放速率拓展速度范围；对比逐风格判别器或生成式动作先验，其风格库固定、不能直接接纳新风格，但只需单速度示例而不需额外生成网络。

## 结论

可变节奏和残差将循环示范从固定回放扩展到速度与地形控制；真实楼梯 41/42 跨越并不消除感知失败、跳阶和安全边界。

## 关联页面

- [人形机器人移动](../tasks/humanoid-locomotion.md)：在速度、航向、周期风格控制任务中评估步频与步幅。
- [楼梯与障碍感知移动](../tasks/stair-obstacle-perceptive-locomotion.md)：以局部高程图调整步态，仿真与真实楼梯的几何和速度命令不同。

- [Walk Like This](./paper-walk-like-this-stylized-locomotion.md)：示例风格编码+自回归扩散+跟踪器，与 AI-MP 固定循环基元和单阶段残差控制对照。
- [显式楼梯几何条件化](./paper-explicit-stair-geometry-humanoid-locomotion.md)：从点云预测楼梯几何参数，区别于 AI-MP 使用局部高程采样。

## 参考来源

- [论文通读归档](../../sources/papers/aimp_arxiv_2612_39146.md)
- [项目页归档](../../sources/sites/aimp-project.md)
- [arXiv PDF v1](https://arxiv.org/pdf/2612.39146v1)

## 推荐继续阅读

- [显式楼梯几何条件化](./paper-explicit-stair-geometry-humanoid-locomotion.md)：比较几何参数与高程网格接口。
- [Walk Like This](./paper-walk-like-this-stylized-locomotion.md)：对照风格生成与跟踪式控制。

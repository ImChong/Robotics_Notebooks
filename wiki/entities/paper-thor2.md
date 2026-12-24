---
type: entity
tags: [paper, humanoid, whole-body-control, force-aware, motion-tracking, unitree-g1, baai]
topic: [loco-manipulation, motion-imitation]
status: complete
project_id: thor2
arxiv: "2612.05666"
project: "https://baai-aether.github.io/Thor2/"
venue: "arXiv 2026 (v1, 2026-12-03)"
updated: 2026-12-24
summary: "Thor2（arXiv:2612.05666v1，BAAI）用同步人体姿态与双手三维力先验、动力学可行缩放及有界特征残差训练 G1 带载跟踪；mjlab 混合测试 TSR 85.33%、40 kg 真机拉车 14/15，仿真自主 VLA 推车最高提升 50 pp；部署不读手部力传感器。"
original:
  - ../../sources/papers/thor2_arxiv_2612_05666.md
sources:
  - ../../sources/papers/thor2_arxiv_2612_05666.md
  - ../../sources/sites/thor2-project.md
related:
  - ./paper-hrl-stack-42-thor.md
  - ./paper-motion2force.md
  - ./paper-wbi-arena.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/reinforcement-learning.md
  - ../tasks/loco-manipulation.md
  - ../../roadmap/depth-bfm.md
  - ../../roadmap/depth-loco-manipulation.md
---

# Thor2：对齐运动—力先验的人形全身控制（Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion–Force Priors）

**Thor2** 将人形强接触全身控制从 [Thor](./paper-hrl-stack-42-thor.md) 的「启发式力自适应倾身 + 合成随机扰动」推进为「时空对齐的人类运动—力先验 + 有界特征残差适配 + 无力传感潜变量估计」。

| 核心信息 | 内容 |
|---|---|
| 作者 | Gangyang Li、Weitao Zhang、Hongwu Wang、Hongzhe Shi、Chenhao Yu、Zhongyuan Wang、Shaqi Luo（† 通讯作者） |
| 机构 | 北京智源人工智能研究院（BAAI） |
| 版本 | arXiv:2612.05666v1 [cs.RO]（2026-12-03，8 页、6 图、3 表） |
| 平台与仿真 | Unitree G1（29 DoF）；训练于 mjlab（8×A100 40 GB，约 12 小时），VLA 闭环验证于 Isaac Lab |
| 开源状态 | 未见公开代码/权重/数据（`BAAI-AETHER/Thor2` 仅含静态网页、PDF 与演示视频） |

## 一句话定义

Thor2 让 Unitree G1 从同一时刻采集并经动力学可行缩放的全身动作与双手三维力中学到相位耦合的带载补偿，同时借助有界特征残差尽可能保住无外载跟踪精度，并在真机部署时仅凭观测历史估计力感知潜变量而无需手部力传感器。

## 英文缩写速查

| 缩写 | 英文全称 | 在此处的意义 |
|---|---|---|
| GMR | General Motion Retargeting | 将 PICO 采集的人体全身姿态重定向到 29-DoF Unitree G1 |
| PPO | Proximal Policy Optimization | 阶段 1 无载基础策略、阶段 2 带载适配与阶段 4 学生微调算法 |
| FATS | Force-Aware Tracking Score | 0–100 的带载跟踪综合分数（沿用 ThorArena / WBI-Arena 体系） |
| SR / TSR | Survival Rate / Tracking Success Rate | SR 只要求不跌倒/急停完成回合；TSR 额外限制跟踪越界持续时间 <0.20 s |
| LP | Linear Programming | 用于求解逐帧力缩放可行区间及变化率受限的平滑缩放因子 |
| VLA | Vision-Language-Action | 闭环自主推拉小车实验中的高层策略（GR00T 与 $\pi_{0.5}$） |

## 为什么重要

- **运动轨迹本身存在动力学歧义**：相同的向前伸手可能是空手挥动，也可能是拉重门或顶住货架。纯随机扰动无法教会策略「哪个接触相位对应哪一方向的推拉力」。
- **缓解鲁棒性—保真度权衡**：与 [Thor](./paper-hrl-stack-42-thor.md) 偏重强拉拽的解耦三分体不同，Thor2 瞄准通用全身动作跟踪；有界特征残差使策略在适配外载的同时尽量不破坏 Stage-1 无载特征流形。
- **衔接高层自主操作与基准**：论文与 [WBI-Arena（原 ThorArena）](./paper-wbi-arena.md) 和 [Motion2Force](./paper-motion2force.md) 形成互补三角——Thor2 提供实测对齐先验与策略，Motion2Force 提供无传感合成可行力增强，WBI-Arena 负责标准化力回放与闭环诊断。

## 流程总览

```mermaid
flowchart LR
    A["PICO 4 Ultra 姿态 (200 Hz)\n+ 双手 HKVL-56B 三维力 (1000 Hz)"] --> B["校零/重力补偿/滤波\n坐标变换与 GMR 重定向"]
    B --> C["动力学可行缩放 LP\n+ 0.9/1.1 变速与镜像增强"]
    D["公开动作 (SEED/AMASS/OMOMO/LaFAN1)\n+ 三角波随机手部力 (~50 N)"] --> E["双源混合训练 (默认 p=0.5)"]
    C --> E
    F["阶段 1: 无载 PPO 基础教师"] --> E
    E --> G["阶段 2: 适配教师\n有界特征残差 0.05 tanh(R(x))"]
    G --> H["阶段 3: 冻结学生 Actor\n历史观测 MSE 拟合特权潜变量"]
    H --> I["阶段 4: 冻结估计器\nPPO 闭环微调学生"]
    I --> J["50 Hz 输出 29-DoF 关节 PD 目标\n(部署无手部力传感器)"]
```

## 核心原理与方法

1. **便携式同步采集（§III-A）**：可穿戴 PICO 4 Ultra（头显 + 双手柄 + 腰/双踝追踪器，最高 200 Hz、约 20 ms 延迟）经内置全身 IK 重建人体姿态；双手各装一颗 **HKVL-56B** 三轴力传感器（$\pm 200\text{ N}$、1000 Hz）。统一时钟时间戳对齐后，对原始力信号做校零、重力补偿与低通滤波，再通过标定旋转 $R_{H\leftarrow S}\in\mathrm{SO}(3)$ 转至手部局部坐标系。
2. **动力学可行缩放与相位对齐增强（§III-B）**：经 GMR 重定向到 29-DoF G1 后，用共享逐帧缩放系数 $\alpha_t\in[0,1]$ 等比缩放双手力（保留方向和左右力比）：
   $$\mathbf{M}_t\ddot{\mathbf{q}}_t+\mathbf{h}_t=\mathbf{S}^\top\boldsymbol{\tau}_t+\mathbf{J}_{c,t}^\top\mathbf{f}_{c,t}+\alpha_t\mathbf{J}_{h,t}^\top\mathbf{F}_{h,t}$$
   在力矩裕度 $|\boldsymbol{\tau}_t|\le 0.8\,\boldsymbol{\tau}_{\max}$ 与内接八边形摩擦锥（$\mu=0.6$）约束下，每帧解两个 LP 得可行区间 $[\underline{\alpha}_t, \overline{\alpha}_t]$，再解变化率受限的整段 LP（$|\tilde{\alpha}_{t+1}-\tilde{\alpha}_t|\le\delta$）最大化保留力幅并抑制跳变；孤立不可行帧线性插值桥接，持续不可行片段剔除。随后对动作与力同步做 0.9×/1.1× 变速与左右镜像，保留 **5,000+ 自采片段（20+ 小时）**。
3. **双源数据混合（§III-B2 / §III-C2）**：与 **13,000+ 公开动作片段（45+ 小时，SEED / AMASS / OMOMO / LaFAN1）** 按默认片段采样概率 $p=0.5$ 混合（注：是按片段等概率，并非时长各占一半）。自采片段逐帧回放可行力；公开动作施加手部局部系三维三角波随机力（单手峰值约 50 N）。
4. **四阶段渐进训练与有界特征残差（§III-C）**：
   - **Stage 1（无载基础教师）**：50 Hz PPO 策略输出 29 维关节位置偏置作为 PD 目标；特权编码器接收基座线速度、关键点误差、足地接触力与双手外力（本阶段置零）。
   - **Stage 2（外力适配教师）**：在仿射动作头 $\boldsymbol{\mu}(\mathbf{h})=\mathbf{W}\mathbf{h}+\mathbf{b}$ 前插入有界残差分支：
     $$\mathbf{h}'=B(\mathbf{x})+0.05\,\tanh\!\bigl(R(\mathbf{x})\bigr)$$
     联合更新骨干 $B(\cdot)$、残差 $R(\cdot)$、动作头与特权编码器——既保留大容量适应强载荷，又以有界修正避免破坏 Stage-1 特征流形。
   - **Stage 3（状态估计优化）**：用 Stage-2 教师初始化并冻结学生 actor，在学生自身 rollout 诱导的状态分布下，用 MSE 让历史观测估计器拟合教师特权潜变量。
   - **Stage 4（闭环策略微调）**：冻结估计器，短预热 critic 后以 PPO 端到端微调学生 actor，并加入关节加速度惩罚提升真机平滑度。

## 源码运行时序图

**不适用**：截至 2026-12-24，已核对 arXiv:2612.05666v1 全文及[官方项目页](https://baai-aether.github.io/Thor2/)；GitHub 仓库 `BAAI-AETHER/Thor2` 仅托管静态网页与媒体素材，未发布可运行的训练/推理代码、权重或自采运动—力数据集。

## 工程实践

- **分维度验收**：不要把无载跟踪精度、预录力回放、随机扰动抗扰和真实动态接触混成单一总分。单报 SR 容易掩盖手部漂移，宜联报带 0.20 s 越界时限的 TSR（上/下身关键点 75 mm、水平根位 300 mm、双手 150 mm、根/手姿态 $30^\circ$）与双手位置误差 95 分位数 $E_H^{95}$。
- **标定与物理检查**：重点核对双手局部力坐标对齐、采集同步延迟、LP 缩放后的可行区间边界及保护停机口径；**勿将小车总质量等同于手部实际拉力**。
- **双源配比参考**：图 4 在 $p\in\{0, 0.25, 0.5, 0.75, 1\}$ 上呈明显非单调趋势，总体性能在 $p\in[0.5, 0.75]$ 达峰（$E_U$ 与 $E_{\text{rot}}$ 在 $p=0.5$ 最优，$E_L$ 在 $p=0.75$ 最优），纯自采（$p=1$）会因动作覆盖不足而退化。

## 实验与评测

### 自采测试集消融（表 I，三种手部加载条件）

| 配置 | 条件 | FATS ↑ | TSR (%) ↑ | $E_U$ (mm) ↓ | $E_R$ (m) ↓ | $E_H^{95}$ (mm) ↓ |
|---|---|---:|---:|---:|---:|---:|
| **Ours (Full)** | dataset | **86.94** | **89.82** | **17.02** | **0.219** | **93.22** |
| Mismatched Forces | dataset | 78.21 | 82.34 | 21.89 | 0.230 | 119.93 |
| Random Force Only | dataset | 68.70 | 70.36 | 34.70 | 0.260 | 135.06 |
| w/o Feature Residual | dataset | 81.15 | 79.94 | 19.04 | 0.221 | 100.25 |
| w/o External Forces | dataset | 62.82 | 64.67 | 35.75 | 0.674 | 145.85 |
| **Ours (Full)** | none | 92.73 | 93.41 | 12.29 | 0.161 | 61.90 |
| w/o Feature Residual | none | 83.29 | 81.44 | 24.79 | 0.216 | 99.16 |
| w/o External Forces | none | **93.82** | **94.31** | **8.13** | **0.145** | **58.12** |

（注：打乱配对后力分布完全一致，但 dataset 条件下 FATS 降 8.73 分、TSR 降 7.48 pp；去掉特征残差后 none 条件下 FATS 暴跌 9.44 分、TSR 跌 11.97 pp、$E_U$ 翻倍。）

### 基线控制器带载跟踪（表 II，mjlab 固定混合测试集）

| 方法 | FATS (0–100) ↑ | SR (%) ↑ | TSR (%) ↑ | $E_U$ (mm) ↓ | $E_L$ (mm) ↓ | $E_R$ (m) ↓ | $E_{\text{rot}}$ (°) ↓ | $E_H^{95}$ (mm) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Thor2 (Ours)** | **83.26** | **92.81** | **85.33** | **20.18** | **32.45** | **0.325** | **3.69** | **104.67** |
| HEFT | 72.28 | 86.83 | 78.14 | 24.12 | 32.52 | 0.518 | 5.38 | 109.57 |
| SONIC | 62.65 | 81.44 | 71.86 | 25.38 | 44.79 | 0.542 | 5.77 | 121.51 |
| TWIST2 | 56.80 | 76.05 | 68.86 | 27.23 | 41.64 | 0.713 | 15.56 | 138.62 |
| GMT | 51.38 | 73.35 | 63.77 | 30.14 | 42.13 | 0.581 | 28.47 | 159.48 |

### 真机受控拉车与 Isaac Lab 自主 VLA（图 5 & 表 III）

- **真机 40 kg 小车后拉（15 次/控制器，预录参考动作，无操作者补偿）**：Thor2 **14/15（93.3%）**、仅随机力 9/15（60.0%）、SONIC 2/15（13.3%）。
- **Isaac Lab 自主推拉小车（60–150 kg 随机车重，1 m 目标，40 s 时限，每配置 180 次）**：

| 高层策略 | 低层控制器 | 拉车成功率 | 拉车 Stage 2 | 推车成功率 | 推车 Stage 2 |
|---|---|---:|---:|---:|---:|
| GR00T | **Thor2** | **81.11%** | **92.41%** | **73.33%** | **85.16%** |
| GR00T | SONIC | 54.44% | 60.87% | 23.33% | 25.93% |
| $\pi_{0.5}$ | **Thor2** | **62.78%** | **88.98%** | **47.22%** | **70.83%** |
| $\pi_{0.5}$ | SONIC | 42.22% | 61.79% | 12.78% | 21.10% |

（注：Stage 1 抓握率两者接近，差距主要集中在 Stage 2 持续带载推拉；且两套 VLA 各自使用匹配底层采集的 100 条仿真示范微调，并非零改动替换底层。）

## 与其他工作对比

| 维度 | Thor2 | [Thor](./paper-hrl-stack-42-thor.md) | [Motion2Force](./paper-motion2force.md) | [WBI-Arena](./paper-wbi-arena.md) |
|---|---|---|---|---|
| 定位 | 带载全身控制策略 | 强接触三分体全身反应策略 | 运动条件可行力数据增强 | 统一力回放 + 闭环评测基准 |
| 力先验来源 | 便携 VR+三轴力传感器实测配对 | 合成随机外力 + 准静态 FAT2 目标 | 动量平衡/摩擦锥/力矩预算采样 | 实测同步运动—力回放（600 条） |
| 关键取舍 | 保住无载精度但依赖自采硬件 | 大力输出强但不做通用轨迹跟踪 | 免实测力传感但仅覆盖单任务 | 暴露排名反转但仅限仿真 |

## 结论

**同步采集并联合重定向的运动—力先验，配合有界特征残差，是兼顾带载全身补偿与无载跟踪精度的有效路径。**

1. **相位配对本身带来可测增益** — 表 I 保持相同力分布仅打乱配对时，TSR 降 7.48 pp、FATS 降 8.73 分，说明关键信息在于接触阶段与推拉方向的对应关系。
2. **有界特征残差显著抑制无载退化** — 去掉残差支路使 none 条件下 FATS 跌 9.44 分、$E_U$ 翻倍；双源配比建议在 $p\in[0.5, 0.75]$ 之间权衡接触精度与动作覆盖。
3. **勿用无越界时限的 SR 掩盖手部漂移** — 应联合报告 TSR 与双手 $E_H^{95}$，并分开验收无载、预录力回放与自主闭环操作。
4. **高层 VLA 收益主要出现在接触后的 sustained loading** — 见表 III 及 [WBI-Arena](./paper-wbi-arena.md) 的跨任务结果：THOR2 在重推拉/按泵上大幅领先 SONIC，但在轻载摆箱等任务上并非全面占优。
5. **当前仍无公开代码、权重或配对数据** — 部署侧不读力传感的设计虽便于迁移，但社区暂不能直接复现。

## 局限与风险

- 仅验证一台 Unitree G1 平台；真机定量对照为 15 次受控拉车，其余日常任务主要为 VR 遥操作展示。
- 仿真 VLA 推车最高 +50 pp 的提升尚未在真机完整自主链路上复验；且表 III 属于各自微调后的端到端配对，不等同于固定高层策略直接换底座。
- 与 [WBI-Arena](./paper-wbi-arena.md) 交叉对照可见，Thor2 在 0.25/1 kg 摆箱闭环任务上的接触建立与运送完成率反低于 SONIC，说明力回放优势不能无条件外推。
- 官方尚未开放训练代码、权重与自采运动—力数据集；本库未进行训练、仿真或真机复跑。

## 关联页面

- [Thor（v4）](./paper-hrl-stack-42-thor.md) — 同一研究线的初代工作，基于 FAT2 与三分体解耦
- [Motion2Force](./paper-motion2force.md) — 不依赖实测力传感器的物理可行双手力轨迹增强
- [WBI-Arena（原 ThorArena）](./paper-wbi-arena.md) — 在统一力回放与闭环任务中系统评测 THOR2 与 SONIC 等控制器
- [全身动作跟踪](../methods/whole-body-motion-tracking.md) · [强化学习](../methods/reinforcement-learning.md) · [Loco-Manipulation](../tasks/loco-manipulation.md)
- [BFM 纵深路线](../../roadmap/depth-bfm.md) · [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [Thor2 官方全文与核对记录](../../sources/papers/thor2_arxiv_2612_05666.md)
- [Thor2 官方项目页核查](../../sources/sites/thor2-project.md)
- [论文 HTML（§§I–V、图 1–6、表 I–III）](https://arxiv.org/html/2612.05666v1)

## 推荐继续阅读

- [BAAI AETHER · Thor2 项目页与演示视频](https://baai-aether.github.io/Thor2/)
- [arXiv:2612.05666v1 PDF](https://arxiv.org/pdf/2612.05666v1)
- 先读第 III-B 节的动力学可行力缩放 LP，再对照表 I（相位消融）与表 II（跨控制器对比），最后结合 [WBI-Arena](./paper-wbi-arena.md) 表 II 观察闭环排名边界。

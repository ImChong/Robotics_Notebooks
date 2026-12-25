---
type: entity
project_id: wbi-arena
arxiv: "2607.06052"
project: "https://baai-aether.github.io/WBI-Arena/"
venue: "arXiv 2026 (v2, 2026-12-16; v1 原名 ThorArena)"
summary: "WBI-Arena（arXiv:2607.06052v2，原名 ThorArena，BAAI/TUM）统一 600 条同步人类运动—力回放（mjlab，FATS）与 10,080 回合分级物理难度闭环评测（Isaac Lab，7 策略 × 2 WBC）；揭示打乱力时序虚高 FATS、回放排名不保证外推至闭环（轻载摆箱全 7 策略均在 SONIC 上更高）与接触→运动瓶颈。"
status: complete
updated: 2026-12-24
tags: [paper, benchmark, evaluation, humanoid, whole-body-control, physical-interaction, force-aware, unitree-g1, baai, tum]
topic: [evaluation, loco-manipulation]
original:
  - ../../sources/papers/wbi_arena_arxiv_2607_06052.md
sources:
  - ../../sources/papers/wbi_arena_arxiv_2607_06052.md
  - ../../sources/sites/wbi-arena-project.md
related:
  - ./paper-hrl-stack-42-thor.md
  - ./paper-thor2.md
  - ./paper-motion2force.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/reinforcement-learning.md
  - ../tasks/loco-manipulation.md
  - ../../roadmap/depth-embodied-eval.md
  - ../../roadmap/depth-loco-manipulation.md
---

# WBI-Arena：面向物理交互的人形全身智能基准（WBI-Arena: Benchmarking Humanoid Whole-Body Intelligence in Physical Interaction）

**WBI-Arena**（v1 原名 **ThorArena**，2026-12-16 的 v2 大幅修订版）将「参考驱动的同步力回放」与「目标驱动的分层闭环评测」统一到同一基准下，用于在 Unitree G1 上同时隔离底层全身控制器（WBC）的带载执行能力与高层策略—控制器联合部署的物理交互瓶颈。

| 核心信息 | 内容 |
|---|---|
| 作者 | Chenhao Yu（*）、Hongwu Wang（*）、Weitao Zhang（*，共同一作）、Youhao Hu、Jiachen Zhang、Gangyang Li、Alois Knoll（2）、Shaqi Luo（† 通讯作者） |
| 机构 | 1 北京智源人工智能研究院（BAAI）；2 慕尼黑工业大学（TU Munich） |
| 版本 | arXiv:2607.06052v2 [cs.RO]（v1 2026-07-07 原名 *ThorArena*；v2 2026-12-16 更名 *WBI-Arena* 并全面更新框架与实验） |
| 规模 | 600 条同步人类运动—力回放序列（6 任务 × 100）+ 10,080 个闭环回合（4 任务 × 3 难度 × 7 策略 × 2 WBC × 60 留出场景） |
| 仿真器 | 力回放：mjlab；闭环评测：Isaac Lab（均为 5 ms 物理步 / 20 ms WBC 周期） |
| 开源状态 | 宣称将开源 / 截至 2026-12-24 未发布（`BAAI-AETHER/WBI-Arena` 仅含项目静态网页、PDF 与 BibTeX） |

## 一句话定义

WBI-Arena 通过配对 600 条人类同步运动—力回放（隔离 WBC 带载跟踪）与 10,080 回合分级物理难度闭环评测（记录接触与物体运动过程日志），揭示力时序结构、排名跨模式反转以及被二值成功率掩盖的接触到运动瓶颈。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBI | Whole-Body Intelligence | 结合目标、视觉与本体感知协调全身物理交互的能力 |
| WBC | Whole-Body Controller | 执行参考动作并在接触外力下维持平衡的底层全身控制器 |
| FATS | Force-Aware Tracking Score | 0–100 综合分：按力分位加权 13 关键点 RMSE 并乘以存活比例 |
| VLA | Vision-Language-Action | 闭环评测中驱动 WBC 的高层策略类别（如 $\pi_{0.5}$、GR00T N1.7 等） |
| WAM | World-Action Model | 闭环评测覆盖的高层策略类别之一（如 GigaWorld-Policy、Fast-WAM） |
| GMR | General Motion Retargeting | 将 PICO 4 Ultra 采集的人体运动重定向到 Unitree G1 的方法 |

## 为什么重要

- **解决闭环评估的混杂变量**：不同高层策略即便面对同一物体质量与初态，也会产生截然不同的接触时机、姿态和外力历史，导致底层 WBC 对比失真；而纯固定载荷回放又漏掉了自主交互决策。双模设计正好互补。
- **揭示「排名反转」实证**：THOR2 在全部 6 个力回放任务上领先 SONIC（均值 81.70 vs. 69.89），但在 0.25 kg 与 1 kg 摆箱闭环任务上，**全部 7 类高层策略在 SONIC 上反而成功率更高**（51.0% vs. 16.9%；35.7% vs. 9.5%）。
- **暴露力时序与过程瓶颈**：打乱力帧顺序会虚高平均 FATS；逐步过程日志定位到 4 kg 摆箱在 SONIC 上 377/420 回合接触成功却仅抬起 0.98 cm（0% 成功），定位了二值成功率完全看不见的接触→运动断层。

## 流程总览

```mermaid
flowchart TB
    subgraph R["模式一：参考驱动力回放 (mjlab, 5ms/20ms)"]
        R1["600 条同步人类运动-力序列\n(PICO 4 Ultra + 力传感钩, 6 任务)"] --> R2["GMR 重定向至 G1\n统一 50 Hz, 缩放 alpha 与时序扰动 psi"]
        R2 --> R3["4 个冻结 WBC:\nTHOR2 / TWIST2 / GMT / SONIC"]
        R3 --> R4["13 关键点按力分位加权 RMSE\n+ 存活比例 -> FATS"]
    end
    subgraph C["模式二：目标驱动闭环评测 (Isaac Lab, 5ms/20ms)"]
        C1["4 类分级物理任务 (3 难度)\n摆箱 / 推车 / 按泵 / 拉车"] --> C2["7 类高层策略 (RGB + 语言 + 64D 本体)\n输出 K x 40 动作块"]
        C2 --> C3["适配层 A_D + 2 个冻结 WBC\n(THOR2 / SONIC)"]
        C3 --> C4["10,080 回合过程日志:\n接触事件 / 物体位移 / 终止原因 / 成对胜率"]
    end
    R3 -.->|"共享冻结 WBC 权重"| C3
```

## 核心原理与方法

1. **参考驱动力回放（§III-B，mjlab）**：
   - 使用 PICO 4 Ultra + 带力传感器挂钩以 90 Hz 采集共享时间戳的 24 个人体关节位姿与双手三维力，经 GMR 重定向到 Unitree G1 并统一重采样至 50 Hz，共 **6 任务 × 100 = 600 条**序列。
   - 仿真中将局部传感器力转入当前手部姿态对应的世界系，并支持幅值缩放 $\alpha \in \{0, 0.25, 0.5, 0.75, 1, 1.25\}$ 与时序扰动 $\psi(t)$（圆周平移 $\pm 0.25/\pm 0.50\text{ s}$、0.5 s 块打乱、逐帧打乱）：
     $$\mathbf{f}_{h,t}^{\text{world}}=\alpha\,\mathbf{R}_{h,t}^{\text{sim}}\,\mathbf{R}_{s\to h}\,\mathbf{f}_{h,\psi(t)}^{\text{sensor}}$$
   - 取 13 个关键点（头及双侧手/腕/肩/髋/膝/踝）相对于根位姿的误差，按总力幅 $F_t$ 的 33/66 分位划为低/中/高力段，加权误差与单回合分数为：
     $$E_i=\sqrt{0.2E_{i,\text{low}}^2+0.3E_{i,\text{mid}}^2+0.5E_{i,\text{high}}^2},\quad S_i=100\exp\!\left(-\frac{E_i}{0.15\text{ m}}\right)\min\!\left(\frac{T_i}{T_i^{\text{ref}}},1\right)$$
     平均即为 FATS；同时单列高力 RMSE（mm）与存活比例。
2. **目标驱动闭环评测（§III-C，Isaac Lab）**：
   - 四类物理分级任务：摆箱上架（**0.25 / 1 / 4 kg**）、推车 1 m（**10 / 50 / 140 kg**）、按泵 10 cm（**120 / 300 / 500 N/m**，均含 10 N 预载，目标处阻力 22/40/60 N）、拉车 1 m（**25 / 50 / 110 kg**）。
   - 策略每查询步输入语言指令 $\ell$、前视 RGB $\mathbf{I}_t$ 和 64-D 本体（6-D 相对朝向 + 29 关节角 + 29 关节速），输出 $K\times 40$ 动作块（平面位移 2 + 根高 1 + 根朝向 6 + 关节目标 29 + 双手开合 2），经适配器 $\mathcal{A}_D$ 转送冻结 WBC。
   - **成对执行质量对比**：同一 WBC 内，在两策略共同成功的同任务/同难度/同初态回合上，比较完成时间、正关节功与指令加速度 RMS（29 个非手指关节）的成对胜率。
   - 每任务使用一致来源的遥操作仿真增强数据按任务 × WBC 独立训练/微调策略，共 $4\times 7\times 2\times 3\times 60=10{,}080$ 回合。

## 源码运行时序图

**不适用**：截至 2026-12-24，论文 §V 声明 "We will release the WBI-Arena suite publicly"，但 [项目页](https://baai-aether.github.io/WBI-Arena/) 与 GitHub 仓库 `BAAI-AETHER/WBI-Arena`（README 明言 "This repository hosts the project website"）仅托管静态网页、PDF 和 BibTeX，未发布可执行评测代码、600 条运动—力序列或 Isaac Lab 场景。

## 工程实践

- **不可只看单一总分或终态成功率**：回放要同时报 FATS、高力 RMSE 和存活比例；闭环要同时报成功率、过程里程碑与共同成功回合的成对效率（完成时间/正功/加速度 RMS）。
- **控制时序扰动必不可少**：评估新 WBC 时必须使用时间连续的真实/对齐力剖面，不要仅靠逐帧独立采样的力分布近似持续负载。
- **区分模式口径**：力回放在 mjlab、闭环评测在 Isaac Lab，两模式内部横向比较严格配对，跨模式通过共享冻结 WBC 权重建立关联，勿把两者分数直接相减。

## 实验与评测

### 力回放主结果（表 I，$\alpha=1$ FATS，6 任务 × 100 序列）

| 参考任务 | [THOR2](./paper-thor2.md) | TWIST2 | GMT | SONIC |
|---|---:|---:|---:|---:|
| Table wiping | **85.83** | 80.88 | 72.83 | 76.64 |
| Container lowering | **81.83** | 79.06 | 78.85 | 67.19 |
| Container lifting | **88.10** | 83.76 | 78.01 | 80.14 |
| Chair pulling | **74.94** | 68.70 | 65.11 | 67.73 |
| Chair pushing | **76.84** | 51.68 | 51.58 | 49.65 |
| Cooperative carrying | **82.65** | 78.64 | 78.87 | 77.98 |
| **六任务均值** | **81.70** | 73.79 | 70.87 | 69.89 |

- **幅值与时序效应**：$\alpha$ 从 0 增至 1.25 时，24 组平均 FATS 由 80.70 降至 70.78；$\alpha=1.25$ 时 THOR2 保留 95.0% 无载分，SONIC 仅 83.0%（高力 RMSE 60.37 mm），GMT 存活率最低（87.2%）。固定 $\alpha=1$ 仅做圆周平移（$\pm 0.25/\pm 0.50\text{ s}$）均值几乎不变（74.15–74.22 vs. 74.13）；**但 0.5 s 块打乱和逐帧打乱将均值虚高至 75.65 与 76.51**（高力 RMSE 由 42.66 mm 降至 38.86 mm，存活比例由 95.3% 升至 97.3%）。

### 闭环评测核心摘录（表 II，10,080 回合，总成功 2,497 = 24.8%）

| 任务与高亮对比（每格 60 留出场景） | SONIC 侧代表结果 | THOR2 侧代表结果 | 关键现象 |
|---|---|---|---|
| 摆箱 0.25 kg / 1 kg / 4 kg | LingBot-VLA 2.0: 63.3% / 45.0% / 0.0%；全 7 策略均值 51.0% / 35.7% / 0.0% | Xiaomi-Robotics-1: 35.0% / 20.0% / 6.7%；全 7 策略均值 16.9% / 9.5% / 1.0% | **0.25 kg 与 1 kg 全 7 策略均在 SONIC 上更高**（排名反转） |
| 推车 10 / 50 / 140 kg | InternVLA-A1.5: 53.3% / 31.7% / 0.0%；Xiaomi-Robotics-1 140 kg 仅 **1.7%** | Xiaomi-Robotics-1: 61.7% / 75.0% / **73.3%**；LingBot-VLA 2.0 140 kg 61.7% | SONIC 随重量骤降至 0.2% 均值，THOR2 在 140 kg 仍维持 37.6% 均值 |
| 按泵 120 / 300 / 500 N/m | InternVLA-A1.5: 51.7% / 46.7% / 45.0%；GigaWorld-Policy 500 N/m **26.7%** | GigaWorld-Policy: 71.7% / 68.3% / **71.7%**；Xiaomi-Robotics-1 500 N/m 68.3% | THOR2 对刚度几乎不敏感（均值 48.1% vs. 47.9%） |
| 拉车 25 / 50 / 110 kg | InternVLA-A1.5 25 kg 43.3%；110 kg 最高为 LingBot-VLA 2.0 **13.3%** | Xiaomi-Robotics-1: 60.0% / 50.0% / **55.0%** | 重载持续拉拽下 THOR2 明显领先 |

（完整 7 策略 × 4 任务 × 3 难度明细见论文 Table II 与官方项目页；7 策略包括 $\pi_{0.5}$、GR00T N1.7、GigaWorld-Policy、Fast-WAM、LingBot-VLA 2.0、InternVLA-A1.5、Xiaomi-Robotics-1。）

### 过程级失败剖析（§IV-D，表 III）

- **0.25 kg 摆箱轻载分歧**：SONIC 双手接触率 372/420（88.6%），THOR2 为 216/420（51.4%）；在两者都接触且抬升 $\ge 5\text{ cm}$ 的 121 对匹配回合里，SONIC 仍以 79/121（65.3%）高于 THOR2 的 47/121（38.8%），说明差距同时来自接触建立与抬升后运送。
- **4 kg 摆箱接触→运动断层**：SONIC 保持 377/420 接触，但 $\ge 5\text{ cm}$ 抬升从 282 骤降至 88，中位峰值抬升仅 **0.98 cm**（0% 上架成功）。
- **失败位移分布（表 III）**：按泵失败 86.4–94.5% 卡在 `<1 cm` 行程；拉车失败 74.9–80.4% 卡在 `<2 cm` 位移；摆箱失败 `<1 cm` 占比 THOR2（54.4%）显著高于 SONIC（37.8%）；140 kg 推车 Fast-WAM 在 THOR2 下 17/60 抓握推过 0.5 m（15/17 最终成功），SONIC 为 0/60。
- **执行质量与成功率解耦（图 4）**：在共同成功回合上，Fast-WAM 虽总成功仅 119/720（Xiaomi-Robotics-1 为 381/720），但在按泵任务 29/34 共同成功回合里正关节功更低。

## 与其他工作对比

| 维度 | WBI-Arena | HumanoidBench | SIMPLE | BiGym 2.0 | LocoManiLab |
|---|---|---|---|---|---|
| 固定载荷力回放 | **是（600 条实测同步力）** | 否 | 否 | 否 | 否 |
| 闭环策略—WBC 联合评测 | **是（7 策略 × 2 WBC）** | 偏算法对比 | 偏 VLA/策略 | 共享单 WBC | 2 策略 × 5 WBC |
| 分级物理难度 | **是（3 档质量/刚度）** | 部分 | 部分 | 否 | 否 |
| 逐步接触/物体过程日志 | **是（表 III + 里程碑）** | 主要终态 | 主要终态 | 主要终态 | 主要终态 |
| 真机验证 | 否（留作未来） | 否 | 有限真机 | 否 | 3 策略仿真/真机 |

## 结论

**WBI-Arena 证明：只测固定载荷回放或只报闭环终态成功率，都会对人形物理交互系统产生误判。**

1. **力回放排名不能无条件外推至闭环任务** — THOR2 在 6 个回放任务全部第一且重推拉/按泵占优，但在 0.25/1 kg 摆箱上全 7 策略均在 SONIC 上成功率更高。
2. **仅匹配力幅分布会虚高控制器评分** — 逐帧打乱把平均 FATS 从 74.13 抬升到 76.51，评测必须保留真实持续加载的时序相关性。
3. **接触到运动是核心隐藏瓶颈** — 4 kg 摆箱接触率达 89.8% 但 0% 成功（中位抬升 0.98 cm），按泵失败 ~90% 卡在起压前 1 cm，必须辅以过程里程碑日志。
4. **效率指标须与成功率并列解读** — 共同成功回合上的正关节功/耗时优势与总体任务完成率高度任务相关，不可相互代替。
5. **待开源、纯仿真** — 在套件公开与真机扩展前，应将其视作协议参考和实证依据而非可即刻接入的 CI 基准。

## 局限与风险

- 全部评测在仿真（mjlab / Isaac Lab）中进行，尚未开展物理 Unitree G1 真机闭环校准（§V）。
- 高层策略需按任务 × WBC 各自微调（非完全零样本跨控制器迁移）。
- 论文承诺公开但截至 2026-12-24 仍无代码与数据下载入口，第三方暂无法复跑榜单。
- v1（*ThorArena*）与 v2（*WBI-Arena*）标题、作者列表和实验均已大幅改写，引用早期文献（如 Thor2、Motion2Force）时需注意二者指向同一 arXiv ID `2607.06052`。

## 关联页面

- [Thor2](./paper-thor2.md) — 在本基准 6 项回放任务均排名第一，并呈现轻重任务闭环分化
- [Thor（v4）](./paper-hrl-stack-42-thor.md) · [Motion2Force](./paper-motion2force.md) — 同一物理交互研究谱系的控制与数据增强工作
- [全身动作跟踪](../methods/whole-body-motion-tracking.md) · [强化学习](../methods/reinforcement-learning.md) · [Loco-Manipulation](../tasks/loco-manipulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 对照离线回放、闭环任务成功率与接触过程指标。
- [具身模型测评纵深路线](../../roadmap/depth-embodied-eval.md) · [Loco-Manipulation 纵深路线](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [WBI-Arena arXiv v2 原文归档](../../sources/papers/wbi_arena_arxiv_2607_06052.md)
- [WBI-Arena 官方项目页核查](../../sources/sites/wbi-arena-project.md)
- Yu et al., *WBI-Arena: Benchmarking Humanoid Whole-Body Intelligence in Physical Interaction*, arXiv:2607.06052v2, 2026. <https://arxiv.org/abs/2607.06052v2>

## 推荐继续阅读

- [WBI-Arena 官方项目页（含交互表与匹配 rollout 图）](https://baai-aether.github.io/WBI-Arena/)
- [arXiv:2607.06052v2 HTML 全文](https://arxiv.org/html/2607.06052v2)
- [机器人论文阅读笔记：ThorArena（v1 索引）](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/ThorArena__Benchmarking_Humanoid_Physical_Interaction_with_Motion-Force_Demonstrations/ThorArena__Benchmarking_Humanoid_Physical_Interaction_with_Motion-Force_Demonstrations.html)

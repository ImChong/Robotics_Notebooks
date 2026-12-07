# HIL: Hybrid Imitation Learning for Dynamic Athletic Control

> 来源归档（ingest）

- **标题：** HIL: Hybrid Imitation Learning for Dynamic Athletic Control
- **预印本旧题：** HIL: Hybrid Imitation Learning of Diverse Parkour Skills from Videos
- **缩写：** **HIL**（Hybrid Imitation Learning）
- **类型：** paper / physics-based character animation / human-scene interaction
- **期刊：** ACM Transactions on Graphics（TOG）2026
- **arXiv：** <https://arxiv.org/abs/2505.12619>（PDF：<https://arxiv.org/pdf/2505.12619>）
- **TOG PDF：** <https://jiashunwang.github.io/HIL/static/mat/Hybrid_Imitation_Learning_TOG.pdf>
- **项目页：** <https://jiashunwang.github.io/HIL/> — [`sources/sites/hil-project.md`](../sites/hil-project.md)
- **Peng 组索引：** <https://xbpeng.github.io/projects/HIL/index.html>
- **演示视频：** <https://youtu.be/le4248gIMME>
- **作者：** Jiashun Wang, Yifeng Jiang, Haotian Zhang, Chen Tessler, Davis Rempe, Jessica Hodgins, Xue Bin Peng
- **机构：** Carnegie Mellon University；NVIDIA；Simon Fraser University（Peng 双属 NVIDIA / SFU）
- **入库日期：** 2026-06-12
- **再核日期：** 2026-12-07（通读 TOG 2026 终版全 16 页正文及附录 A–C.3，并核查项目页）
- **核对范围：** 2026-12-07 通读 `Hybrid_Imitation_Learning_TOG.pdf`（[TOG 终版](https://jiashunwang.github.io/HIL/static/mat/Hybrid_Imitation_Learning_TOG.pdf) / `arXiv:2505.12619` PDF 全 16 页，抽取文本 1563 行：§1 Introduction – §10 Discussion、Table 1–3、Fig. 1–12 及 Appendix A Summary of Revisions、B Controller Representation B.1–B.3、C Training and Evaluation Details C.1–C.3），并在线核查项目页（`https://jiashunwang.github.io/HIL/`）。
- **通读：** 已完成
- **一句话说明：** 在并行多任务 RL 中联合 **motion tracking** 与 **AMP 式对抗模仿**，用统一 goal-conditioned 观测（无相位 / 无未来姿态）训练单一物理角色控制器，覆盖 **跑酷障碍穿越** 与 **heading / facing 控制**。

## 开源核查（步骤 2.5，2026-12-07 复核）

| 入口 | 结论 |
|------|------|
| 项目页 [jiashunwang.github.io/HIL](https://jiashunwang.github.io/HIL/) | 摘要、演示分区、BibTeX、TOG PDF；顶部挂出 **Unofficial Code** 按钮指向 `jiashunwang/Hybrid-Motion-Imitation`，**无官方 TOG 代码 / 权重** |
| Peng 组页 [xbpeng.github.io/projects/HIL](https://xbpeng.github.io/projects/HIL/index.html) | 指向 PDF / 项目页 / arXiv；**无代码链** |
| [jiashunwang/Hybrid-Motion-Imitation](https://github.com/jiashunwang/Hybrid-Motion-Imitation) | 一作仓，README 自标 **Unofficial implementation and extension of GfR + HIL**，Apache-2.0；**不是** TOG SMPL 角色动画官方代码。任务是 29-DoF Unitree G1 箱攀 / 搬箱，栈为 Holosoma + Isaac Sim |

**结论：** 官方 TOG 角色动画实现 **确认未开源**。G1 侧存在 **可运行的非官方扩展**（训练 / Viser 评测入口齐），归档见 [`sources/repos/hybrid-motion-imitation.md`](../repos/hybrid-motion-imitation.md)。

## 核心摘录

### 1) 问题与动机

- **Motion tracking** 能精确复现单技能，但难以适应新障碍、编排技能序列。
- **纯 AIL/AMP** 更灵活，但易 **mode collapse**（反复用同一动作、与场景脱节）。
- 跑酷需要：多动态特技串联 + 按场景调整行为；参考数据稀缺且缺对齐场景几何。
- TOG 定稿把框架推广到第二任务：**heading control**（目标前进方向 + 朝向），用 ASE sword-and-shield MoCap（约 7 分钟）验证「同一 hybrid 配方可放大到更大运动库」。

### 2) 混合模仿框架

并行两类任务、等概率采样（先 tracking 预训 4B samples，再两模式各半再训 2B）：

| 模式 | 任务 | 奖励 |
|------|------|------|
| **Motion tracking** | 逐帧跟踪参考片段 | 位姿/速度/根高跟踪 \(r^{track}\) + 能量项 + 共享 **style** \(r^{style}\) |
| **Adversarial / AMP** | 跑酷跟目标点，或 heading/facing | 任务奖励 \(r^{task}\) + style \(r^{style}\) |

- **Style reward**：场景条件判别器 \(D(s_{t-n:t}, c_{t-n:t})\)（跑酷 \(n=10\)），采用二分类交叉熵损失 + 梯度惩罚（式 3），\(r^{style}=-\log(1-D(s_{t-n:t}, c_{t-n:t}))\)。输入含过去 10 步骨盆局部线/角速度、各关节局部旋转与速度、手脚末端 3D 局部位置及最近 \(N=60\) 个场景点（Appendix B.2）。heading 任务去掉点云。
- **统一观测**：策略输入角色状态 \(s_t=(h_t, p_t, q_t, \dot p_t, \dot q_t)\) + goal condition \(g_t\)——**不用**相位变量或未来参考姿态。跑酷 goal = agent-centric 最近 \(N=60\) 点（每盒表面均匀采样 15 点，180 维）+ 目标位置 \(l_t\)（tracking 取参考 1–2 s 后根位置，AMP 在障碍附近加 \(\mathcal{N}(0, 0.2)\)）；heading goal = 地面平面单位向量 \((\hat d_t, \hat f_t)\)。Appendix B.1 对照发现 \(10\times 10\times 10\)（20 cm 间距、仅覆盖 \(2\text{ m}^3\)）体素网格在 1000 维开销下仍难以完成 tracking。
- **架构与超参（Appendix B–C.1）**：跑酷策略为 2 层、2 头 Transformer（隐层 256、FFN 512），状态/目标编码器与 PointNet 均为 `[512, 256]` ReLU MLP；critic（另吃任务指示 \(k_t\)）与判别器均为 `[1024, 512]` ReLU MLP。PPO + GAE（\(\gamma=0.99, \tau=0.95\)），actor lr \(2\times 10^{-5}\)，critic/discriminator lr \(1\times 10^{-4}\)，episode 长 400，4×V100 每卡 4096 并行、batch 4096，仿真 120 Hz、策略 30 Hz。
- **奖励权重（Appendix C.1）**：\(w_{task}=w_{style}=0.5\)；跑酷进度项 \(\|p_{t-1}^{root}-l_{t-1}\|-\|p_t^{root}-l_t\|\) 截断至 \([0, 0.05]\) 防抢跑；tracking \(w_p=2.5, w_r=1.5, w_v=0.5, w_\omega=0.5, w_h=1, w_e=0.001\)；heading \(w_{vel}=0.7, w_{face}=0.3, \alpha=0.25, v^*=1.2\)。
- **角色：** SMPL 物理角色；PD 控制 \(\tau_i = k_p(a_{t,i}-q_{t,i})-k_d\dot q_{t,i}\)；固定高斯噪声 \(\sigma_\pi=0.055\)。

### 3) 数据与初始化

- **跑酷：** YouTube 19 clip / 30 s / 15 技能；TRAM 姿态重建 + 体朝向 hint 修地面；交互式盒几何标注；MaskedMimic 式物理 tracker 洗碰撞/抖动/滑步后再当 tracking 正样本与 PSI。
- **Heading：** ASE sword-and-shield MoCap，约 7 分钟（进退、转身、持械保持朝向）。
- **PSI（Perturbed State Initialization）：** 参考初态加高斯扰动，促进技能衔接、减轻 mode collapse。
- **Early termination：** tracking 关节偏离参考 >0.5 m；跑酷 AMP 摔倒或偏目标 >2 m；heading 头高 <0.3 m。
- 训练障碍：每课随机抽 5 个障碍、间距 2–3 m；评测对位置/朝向/尺度加噪声。

### 4) 结果与局限

跑酷（障碍位姿/尺度扰动，Table 1）：

| 方法 | Skill Acc ↑ | Track Err ↓ | Task completion ↑ |
|------|-------------|-------------|-------------------|
| Task Reward | 0.00 | 1.82 | 0.81 |
| AMP | 0.06 | 1.49 | 0.11 |
| ASE | 0.03 | 1.63 | 0.00 |
| MaskedMimic | 0.50 | 0.41 | 0.00 |
| Task Reward w/ ws | 0.15 | 0.54 | 0.86 |
| AMP w/ ws | 0.54 | 0.37 | 0.85 |
| **HIL** | **0.66** | **0.31** | 0.74 |

- HIL **不以最高完成率为目标**：纯任务/AMP-ws 完成率更高，但技能覆盖窄或动作不自然。HIL 在技能准确率与 DTW 跟踪误差上最优。
- 消融（Table 2）：去判别器 `w/o D`（Acc 0.53 / Track Err 0.36 / Completion 0.62）；去 PSI `w/o PSI`（0.50 / 0.37 / 0.52）；判别器去场景 `D w/o scene info`（0.38 / 0.39 / 0.75）；去 critic 任务指示 `w/o k`（0.52 / 0.40 / 0.73，且 critic loss 增大约 5 倍）；完整 `HIL`（0.66 / 0.31 / 0.74）。
- 评测 DTW 口径（Appendix C.3）：用判别器同款角色状态特征算累积欧氏 DTW 后除以 1000，按 root 轨迹与参考片段起止帧距离切分各障碍子片段对齐。
- 鲁棒：\(\sigma=0.05\) 完成率 >70%；\(\sigma=0.1\) 仍 >50%；训 5 障（间距 2–3 m、相对朝向 \([-20^\circ, 20^\circ]\)）、测 20 障（\(\sigma=0.03\)）约 40%。
- 可与 SAMP 坐姿混训（跑酷 + 坐椅子）。
- Heading（Table 3）：HIL Direction 0.94 / Facing **0.97** / Return 227；AMP 方向分略高（0.95）但动作更单；ASE 更自然但任务分低；MaskedMimic 全面崩。

**局限：** 偶发不自然恢复；障碍课默认顺序盒几何；数据外布局/类型适应有限；SMPL 仿真过强可被纯任务基线钻空；论文将真机人形列为未来工作。

## 对 wiki 的映射

- 方法页：[`wiki/methods/hil-hybrid-imitation-learning.md`](../../wiki/methods/hil-hybrid-imitation-learning.md)
- 论文实体：[`wiki/entities/paper-hil-hybrid-imitation-learning.md`](../../wiki/entities/paper-hil-hybrid-imitation-learning.md)
- 交叉更新：
  - [`wiki/methods/amp-reward.md`](../../wiki/methods/amp-reward.md) — 场景条件判别器
  - [`wiki/methods/deepmimic.md`](../../wiki/methods/deepmimic.md) — tracking 分支对照
  - [`wiki/methods/ase.md`](../../wiki/methods/ase.md) — heading 基线与 sword-and-shield 数据
  - [`wiki/methods/mtrg-reference-goal-driven-rl.md`](../../wiki/methods/mtrg-reference-goal-driven-rl.md) — 同作者后人形「参考塑形 + 目标泛化」
  - [`wiki/comparisons/hil-vs-mtrg-vs-zest-parkour-imitation.md`](../../wiki/comparisons/hil-vs-mtrg-vs-zest-parkour-imitation.md)
  - [`wiki/tasks/locomotion.md`](../../wiki/tasks/locomotion.md)
  - [`wiki/tasks/humanoid-locomotion.md`](../../wiki/tasks/humanoid-locomotion.md)
  - [`wiki/entities/holosoma.md`](../../wiki/entities/holosoma.md) — 非官方 G1 扩展栈

## 参考来源（原始）

- TOG PDF：<https://jiashunwang.github.io/HIL/static/mat/Hybrid_Imitation_Learning_TOG.pdf>
- 项目页：<https://jiashunwang.github.io/HIL/>
- arXiv：<https://arxiv.org/abs/2505.12619>
- 视频：<https://youtu.be/le4248gIMME>
- G1 非官方扩展：<https://github.com/jiashunwang/Hybrid-Motion-Imitation>

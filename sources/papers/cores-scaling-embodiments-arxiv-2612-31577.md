# Scaling Embodiments for Robot Manipulation

> 来源归档（paper）

- **类型：** paper
- **简称：** CORES（Cross-embOdiment generalization via Robot Embodiment Scaling）
- **作者：** Bo Ai\*、Shresth Grover\*、Darin Djapri、Etienne Casanova、Marcel Torne、Yixuan Huang、Jiankai Sun、Tom Silver、Anirudha Majumdar、Dhruv Shah、Chelsea Finn（\*Equal contribution）
- **机构：** 斯坦福大学（Stanford University）、普林斯顿大学（Princeton University）
- **日期：** 2026-12-18（arXiv v1，cs.RO，共 7 页；截至 2026-12-23 无附录与后续版本）
- **原文：** <https://arxiv.org/abs/2612.31577>
- **PDF：** <https://arxiv.org/pdf/2612.31577>
- **HTML：** <https://arxiv.org/html/2612.31577v1>
- **项目页：** <https://albertboai.com/embodiment-scaling/>（论文抬头写作 `https://www.albertboai.com/embodiment-scaling`，301 跳转至此）
- **入库日期：** 2026-12-23
- **核对范围：** 通读 arXiv v1 全部 7 页 HTML 与 PDF（摘要、§I–V、公式 (1)–(2)、图 1–8 及参考文献），并视觉核对图 1、4、5、6、7、8 柱状图与曲线数值；v1 无独立附录。另核对官方项目页 `https://albertboai.com/embodiment-scaling/` 及前端 `FACTS` / `links.json` / `arms360.json`。
- **通读：** 已完成

## 原文要点

- **核心假设与问题（§I）：** 现有真机操作数据集仅覆盖数十个稀疏本体（约 50 个常见机械臂），在高维本体设计空间中难以支撑零样本跨本体迁移；纯靠图像隐式推断本体在动力学、驱动与控制频率不同时会出现歧义。CORES 假设：**大规模仿真本体覆盖 + 显式物理参数条件化**可让单一策略零样本控制未见机器人。
- **两阶段本体生成（§III-A，Eq. 1–2）：** 面向 5–7 自由度刚性全驱动旋转关节串联臂 + 夹爪（固定基座或仿 TidyBot++ 全向移动底盘）。先从 50 款常见真机机械臂统计拟合离散变量 $d$（类别分布）与连续变量 $\xi$（边缘核密度估计 KDE + 高斯 copula 保留相关性：$z \sim \mathcal{N}(0,\Sigma),\ \xi_j = F_j^{-1}(\Phi(z_j))$），再经确定性物理构造 $x = g(d,\xi)$ 推导质量/惯量、迭代定点求解各关节峰值力矩及控制器增益，并剔除目标响应不可达的采样本体。
- **本体条件化策略（§III-B）：** 在 $\pi_{0.5}$ 预训练骨干上扩展本体编码 $e$（每个控制维度一个向量：关节位置/轴/限位/驱动质量与惯量/摩擦/力矩限位/伺服增益；加一个机器人级向量：总质量/整机尺寸/控制频率/夹爪开合范围），追加到图像与语言前缀 token 中。动作空间采用规范机器人模型坐标系下的**相对关节位置目标**（horizon $H$）+ 归一化夹爪闭合度 +（移动底盘）平面速度；使用**全局归一化统计量**而非逐本体统计量，以保留零样本迁移能力。
- **数据采集与联合训练（§III-C）：** 仅保留任务可行且目标对相机可见的采样本体，由运动规划器求解、本体自身控制器按采样频率执行。在 $\mathcal{D} = \mathcal{D}_{\text{sim}} \cup \mathcal{D}_{\text{real}}$ 上以 flow matching 联合训练，并用动作掩码 $W$ 将损失限制在对应机器人实际存在的动作维度上。
- **全量训练配方（§IV-A）：** 采样约 **86,000** 个本体、收集 **1.4M** 条仿真示范（实验室 real-to-sim 重建 + MolmoB0T 家庭场景），并混入 **0.55M** 条 MolmoB0T 仿真轨迹与 **79K** 条 DROID 真机轨迹；从 $\pi_{0.5}$ 初始化，batch size 2,048，训练 320K 步。
- **真机零样本评测（§IV-A，图 1、图 4）：** 在 3 个未见真机平台（均无仿真或真机训练数据）上对比 RAX、LAP、OmniAct 与 $\pi_{0.5}$：
  - TidyBot++ Kinova Gen3（Pick-place）：CORES **68%** / RAX 20% / LAP 12% / OmniAct 0% / $\pi_{0.5}$ 0%
  - TidyBot++ xArm7（Whole-arm drawer closing）：CORES **74%** / RAX 0% / LAP 0% / OmniAct 0% / $\pi_{0.5}$ 0%
  - Static YAM（Pick-place）：CORES **72%** / RAX 64% / LAP 16% / OmniAct 10% / $\pi_{0.5}$ 0%
  - 三项均值（图 1）：CORES **71%** / RAX 28% / LAP 9% / OmniAct 3% / $\pi_{0.5}$ 0%
- **显式本体条件化消融（§IV-B，图 6）：**
  - Open drawer（1,581 个本体，变关节构型/尺寸/动力学/控制增益）：已见 81% vs 79%（无条件 $\pi_{0.5}$）；未见 **61%** vs 46%
  - Pick-and-place（仅随机控制频率 5–50 Hz）：已见 **78%** vs 44%；未见 **77%** vs 38%
- **本体数量缩放实验（§IV-C，图 8）：**
  - Open drawer（49→99→198→395→790→1,581 个训练本体）：未见 **10%→19%→32%→38%→50%→61%**（未见饱和迹象）；已见 55%→63%→70%→70%→77%→82%（注：图 6a 报告已见 81%，图 8a/正文 §IV-C 报告 82%）；泛化差距由 45 pp 收窄至 21 pp
  - Pick-and-place（1→2→4→8 个训练控制频率）：未见 5%→34%→77%→79%；已见 13%→51%→78%→86%（数值与项目页 `FACTS.scaling` 一致）
- **原文局限与未披露项：** v1 仅覆盖 5–7 DoF 刚性串联臂 + 夹爪（固定或全向底盘）；未提供试验次数/置信区间、优化器与超参、horizon $H$、`D_sim`/`D_real` 采样配比及完整附录；代码标注 `Code soon` 暂未发布。

## 开放状态

- **论文与项目页：** 已公开（arXiv v1 HTML/PDF；官方项目页 `https://albertboai.com/embodiment-scaling/`）。
- **代码 / 权重 / 数据集：** 截至入库日（2026-12-23），项目页标记 **`Code soon`**（禁用按钮），未列出 GitHub、Hugging Face 或数据集下载链接；详见 [项目页归档](../sites/cores-embodiment-scaling.md)。

## 对 wiki 的映射

- [CORES：Scaling Embodiments for Robot Manipulation](../../wiki/entities/paper-cores-scaling-embodiments.md)

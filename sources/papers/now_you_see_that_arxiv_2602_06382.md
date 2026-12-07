# Now You See That: Learning End-to-End Humanoid Locomotion from Raw Pixels（arXiv:2602.06382）

> 来源归档（ingest）

- **标题：** Now You See That: Learning End-to-End Humanoid Locomotion from Raw Pixels
- **类型：** paper / humanoid locomotion / end-to-end vision / depth augmentation / privileged distillation / multi-critic / multi-discriminator / sim2real
- **arXiv abs：** <https://arxiv.org/abs/2602.06382>
- **arXiv HTML：** <https://arxiv.org/html/2602.06382v1>
- **PDF：** <https://arxiv.org/pdf/2602.06382>（已核对 `arXiv:2602.06382v2`，2026-05-10）
- **项目页：** <https://hellod035.github.io/Now_You_See_That/>
- **代码：** <https://github.com/Hellod035/Now_You_See_That>（截至 2026-12-07 核对提交 `70613d0`，仅含 `README.md` 与 `assets/promo_cover.jpg`，训练与部署代码待发布）
- **会议：** RSS 2026（Accepted，项目页标注）
- **作者：** Wandong Sun*, Yongbo Su*, Leoric Huang*, Alex Zhang, Dwyane Wei, Mu San, Daniel Tian, Ellie Cao, Baoshi Cao, Yang Liu, Finn Yan†, Ethan Xie†, Zongwu Xie†
- **机构：** 哈尔滨工业大学；HONOR Robotics Team
- **入库日期：** 2026-06-11
- **核对范围：** arXiv:2602.06382v2 PDF 全文（Sections I–V、Tables I–VIII、Appendices A–F 及 Tables IX–XVI，共 1974 行提取文本）与 GitHub 仓库 `Hellod035/Now_You_See_That@70613d0`
- **通读：** 已完成
- **一句话说明：** **两阶段** 人形端到端深度 locomotion：特权 **height scan** 上 **多 critic + 多 discriminator AMP** 学统一 teacher，再以 **vision-aware DAgger 蒸馏**（行为克隆 + 去噪 + KL）把知识迁到 **8 步深度增广管线** 下的 **24×32 立体深度**；在 **RDT-Bench** 与两台人形（Orbbec Gemini 336L / RealSense D435i）上零样本完成极端跑酷与 **30+ 级双向长楼梯**。

## 摘要级要点

- **问题：** 视觉人形 locomotion 受 **sim-to-real 感知噪声**（厘米级落脚任务尤甚）与 **异质地形奖励冲突**（单 value 难覆盖楼梯/沟壑/粗糙地形）双重制约。
- **核心思路：** 端到端框架同时攻 **感知迁移** 与 **统一多地形控制**：
  1. **Realistic depth sensor simulation** — 8 步增广管线模拟立体匹配孔洞、距离相关噪声、Perlin 结构化噪声、光学畸变、标定漂移、像素失效与裁剪延迟。
  2. **Vision-aware behavior distillation** — 特权 height scan teacher → 增广深度 student；**DAgger** 式在线收集 + $\mathcal{L}_{behavior}$ + **去噪一致性** $\mathcal{L}_{denoise}$ + **KL 正则** $\mathcal{L}_{kl}$（$\lambda=0.1$）。
  3. **Multi-critic & multi-discriminator terrain learning** — $K=3$ 地形类（楼梯/平台、沟壑、粗糙地形）各配 **critic head + AMP discriminator**；共享 backbone、分地形 reward shaping 与 motion prior。
- **训练管线：**
  - **Stage 1 特权 RL：** 1.6 m×1.0 m ego-centric height scan（0.05 m 分辨率，$21\times33=693$ 点）+ PPO + 分地形 critic/discriminator + 全面动力学 DR。
  - **Stage 2 视觉蒸馏：** student 输入 **增广立体深度**（30×40 → 裁剪 24×32，量程 0.3–2.0 m）+ 本体；teacher 仍用 clean height scan。
- **深度增广管线（Table II 摘要）：** 启动期随机内参/外参/观测延迟 → 每帧：立体融合 → 随机卷积 → 高斯噪声 → Perlin 噪声 → 尺度随机 → 像素失效 → 深度裁剪 → 空间裁剪。
- **评测基准 RDT-Bench：** 用 **CycleGAN** 把仿真/真机非配对深度对齐，**仅评测期** 注入真实风格噪声；四地形（上/下楼梯、45 cm 沟、40 cm 台）× 1024 env × 100 ep；指标 **SR / 平均功率 P / 功率退化比 PDR**。
- **主要仿真结果（RDT-Bench，Table IV）：** 本文 **98.9%** 平均 SR、**5.8%** PDR；优于 Humanoid Parkour Learning [60]（71.0% / 30.9%）、Single Critic/Disc.（82.0%）、Direct RL（54.0%）、BC Only（86.0%）。
- **增广消融（Table V）：** 去掉 **Stereo Fusion** 降幅最大（98.9→90.4% SR）；Calibration Uncertainties、Depth-Dependent Noise 次之。
- **蒸馏消融（Table VII）：** 去掉 $\mathcal{L}_{denoise}$ → 93.4% SR；去掉 $\mathcal{L}_{kl}$ → 96.1%；仅 BC → 86.0%。
- **真机（Table VIII，15 trial/场景）：** 户外楼梯上 **100%**、下 **86.7%**、平台上下 **100%**、**30+ 级长楼梯 100%**、宽沟 **100%**；总 **88/90 = 97.8%**；机载 **50 Hz** 无微调。
- **跨平台：** 主平台 **Orbbec Gemini 336L** 立体深度；同管线迁移至 **Unitree G1 + Intel RealSense D435i**（附录 E 初步结果）。
- **项目页实机场景：** Wild Parkour、上下楼梯、垫脚石、室内跑酷、平衡恢复等。

## 核心摘录（面向 wiki 编译）

### 两阶段训练（Sec. III / Fig. 4）

| 阶段 | 观测 | 机制 | 输出 |
|------|------|------|------|
| **Privileged RL** | Height scan 693 维 + 本体 | $K=3$ critic + $K=3$ discriminator AMP；分地形 reward | Teacher policy $\mu_{priv}$ |
| **Vision-aware Distillation** | 增广深度 24×32 + 本体 | DAgger rollout + $\mathcal{L}_{total}$ | Deploy policy $\mu_{deploy}$ |

### 深度增广八步（Sec. III-A / Table II）

1. **Stereo fusion** — 左右视差一致性阈值 $\tau\in[0.05,0.20]$，失败像素置零（孔洞）。
2. **Random convolution** — $3\times3$ 核模拟光学像差。
3. **Gaussian noise** — $\sigma(d)=|c_0+c_1 d+c_2 d^2|$ 距离相关。
4. **Perlin noise** — 5 octave 结构化干扰。
5. **Scale randomization** — $s\sim\mathcal{U}(0.90,1.10)$ 标定漂移。
6. **Pixel failures** — $p_{zero}=p_{max}=0.001$ 死/饱和像素。
7. **Depth clipping** — $[0.3, 2.0]$ m。
8. **Spatial cropping** — $30\times40 \to 24\times32$。

### 多 critic / 多 discriminator（Sec. III-B）

- 地形类 $k\in\{1,2,3\}$：楼梯与平台（含上下）、沟壑、粗糙地形。
- $V(s_t)=V_{k(s_t)}(s_t)$，$D(s_t)=D_{k(s_t)}(s_t)$；critic 共享 backbone、独立 value head。
- 每类独立 AMP motion dataset。

### 与相邻路线对比（Table I / 索引级）

| 维度 | Now You See That | Humanoid Parkour [60] | SSR | PHP | Extreme Parkour |
|------|------------------|----------------------|-----|-----|-----------------|
| 表示 | **端到端深度** | 端到端深度 | 端到端深度 | 端到端深度 | 端到端深度 |
| 噪声建模 | **全面 8 步增广** | Moderate DR | Moderate | Moderate | Moderate |
| 多地形统一 | **多 critic + 多 disc** | 单策略 | 分地形 AMP | 多技能蒸馏 | 单策略 |
| 训练阶段 | **特权 height → 深度蒸馏** | 直接/标准 DR | **单阶段 PPO** | MM 参考 + 专家 + DAgger | scandots → 深度 DAgger |
| 精细楼梯 | **✓ 双向长程** | ✗ | ✓ | ✓ | ✗ |
| 极端跑酷 | **✓** | ✓ | ✗ | ✓ | ✓（四足） |
| 长程无漂移 | **✓ 30+ 级楼梯** | ✓ | **✓ 1.3 km 户外** | ✓ | ✗ |

### 局限（Sec. V & Appendix E）

- **下楼弱于上楼**（86.7% vs 100%）：重力放大微小误判为不可逆前冲动量，且目标落脚被当前台阶边缘遮挡（立体匹配伪影高发区）。
- **跨平台仅覆盖单一地形**：Unitree G1 + Intel RealSense D435i（Appendix E，Table XVI）仅验证了户外上楼（15/15 = 100.0%），沟壑、高台与下楼跨平台基准仍待后续工作。
- 未来方向：近场更高分辨率深度、预测性落脚。

### 附录工程与超参摘录（arXiv v2 Appendices A–E）

- **准备期传感随机化（Table II）：** 启动时随机一次相机内参 $s_h, s_v \sim \mathcal{U}(0.90, 1.10)$、外参位置/姿态偏置 $\Delta p \sim \mathcal{U}(-0.05, 0.05)^3\text{ m}$、$\Delta \theta \sim \mathcal{U}(-0.10, 0.10)^3\text{ rad}$ 与观测延迟 $d_{frame} \sim \mathcal{U}[2, 4]$ 帧。
- **动力学 DR（Table III）：** 静/动摩擦 $(0.4, 1.2)$、恢复系数 $(0.0, 0.4)$、质量缩放 $(0.8, 1.2)$、COM 偏置 $\pm 0.03\text{ m}$、默认关节角偏置 $\pm 0.03\text{ rad}$、armature 缩放 $(0.5, 1.5)$、刚度/阻尼缩放 $(0.9, 1.1)$、外推速度 $\pm 1.2\text{ m/s}$、IMU 偏置 $\pm 0.04\text{ rad/s}$。
- **网络结构（Appendix A，Tables IX–XI）：**
  - Teacher：Height Scan MLP `693→512→256→128`（SiLU）+ 本体 `96` 拼接（`224`）→ 1 层 `GRU(256)` → Actor MLP `256→512→256→128→29`（初始高斯标准差 `1.0`）。
  - Student：CNN `1×24×32 → Conv2d(32, k=3,s=2,p=1)+SiLU → Conv2d(64)+SiLU → Conv2d(128)+SiLU → Flatten(1536) → Linear(128)` + 同构 `GRU(256)` 与 Actor MLP（输出 29 维，恒定标准差 `0.1`）。
  - Multi-Critic：共享 Height Scan 编码器、GRU 与 `256→512→256→128` 主干，分出 Stair / Gap / General 三个 `128→1` 线性输出头。
- **蒸馏训练配置（Appendix B，Table XII）：** 800 steps/env/iter、4000 iterations、OneCycle 学习率（初值 `1e-3`，`div_factor=10.0`，`final_div_factor=50.0`）、梯度累积 10 步、最大梯度范数 `1.0`、EMA 衰减 `0.997`、`λ_denoise = λ_kl = 0.1`。
- **RDT-Bench CycleGAN 评测器（Appendix C，Tables XIII–XIV）：** 基于约 2 小时、约 20 万帧真机 `24×32` 深度（90%/10% 划分），ResNet-9 生成器 + `70×70` PatchGAN 判别器 + InstanceNorm，训练 200 epoch（`λ_cyc=10.0`，`λ_idt=0.5`）；Sim→Real FID 由 67.2 降至 23.4（KID `8.2×10^-3`），循环一致性 SSIM 0.89 / PSNR 28.3 dB / LPIPS 0.12。
- **分地形奖励设计（Appendix D，Table XV）：** Stairs/Platforms 与 Rough 使用指数速度跟踪 $r_{vel}^{exp}$；Gap 使用方向速度跟踪 $r_{vel}^{dir}$（允许超速以积蓄越障动量）；Stairs/Platforms 额外启用脚周裁剪高程标准差惩罚 $r_{contact}$，抑制踩踏台阶边缘。

## 对 wiki 的映射

- 沉淀实体页：[Now You See That 端到端视觉人形 locomotion（arXiv:2602.06382）](../../wiki/entities/paper-now-you-see-that-humanoid-vision-locomotion.md)
- 交叉更新：[humanoid-locomotion.md](../../wiki/tasks/humanoid-locomotion.md)、[stair-obstacle-perceptive-locomotion.md](../../wiki/tasks/stair-obstacle-perceptive-locomotion.md)、[privileged-training.md](../../wiki/concepts/privileged-training.md)、[sim2real.md](../../wiki/concepts/sim2real.md)、[dagger.md](../../wiki/methods/dagger.md)
- 姊妹对照：[SSR](../../wiki/entities/paper-ssr-humanoid-open-world-traversal.md)、[PHP](../../wiki/entities/paper-hrl-stack-22-perceptive-humanoid-parkour.md)、[Humanoid Parkour Learning（Zhuang et al.）](../../wiki/entities/paper-notebook-humanoid-parkour-learning.md)

## 参考来源（原始）

- 论文：<https://arxiv.org/abs/2602.06382>
- 项目页：<https://hellod035.github.io/Now_You_See_That/>
- 代码仓：<https://github.com/Hellod035/Now_You_See_That>
- 深读笔记（姊妹仓）：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/05_Locomotion/Now_You_See_That_Learning_End-to-End_Humanoid_Locomotion_from_Raw_Pixels/Now_You_See_That_Learning_End-to-End_Humanoid_Locomotion_from_Raw_Pixels.html>

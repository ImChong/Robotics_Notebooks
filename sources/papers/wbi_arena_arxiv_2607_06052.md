# WBI-Arena: Benchmarking Humanoid Whole-Body Intelligence in Physical Interaction

- **一手来源：** [arXiv:2607.06052v2](https://arxiv.org/abs/2607.06052v2) · [PDF](https://arxiv.org/pdf/2607.06052v2) · [HTML](https://arxiv.org/html/2607.06052v2) · [项目页 PDF](https://baai-aether.github.io/WBI-Arena/assets/WBI-Arena.pdf)
- **官方项目页：** [BAAI & TUM · WBI-Arena](https://baai-aether.github.io/WBI-Arena/)（核对归档：[wbi-arena-project.md](../sites/wbi-arena-project.md)）
- **作者：** Chenhao Yu（*）、Hongwu Wang（*）、Weitao Zhang（*，共同一作）、Youhao Hu、Jiachen Zhang、Gangyang Li、Alois Knoll（2）、Shaqi Luo（† 通讯作者）
- **机构：** 1 北京智源人工智能研究院（Beijing Academy of Artificial Intelligence, BAAI）；2 慕尼黑工业大学（Technical University of Munich, TUM）
- **版本：** arXiv:2607.06052v2 [cs.RO]（8 页、5 图、3 表）；v1 提交 2026-07-07（原标题 *ThorArena: Benchmarking Humanoid Physical Interaction with Human Motion-Force Demonstrations*），v2 大幅修订 2026-12-16（更新标题为 *WBI-Arena*、作者列表、双模评测框架与全部实验评测）
- **DOI：** <https://doi.org/10.48550/arXiv.2607.06052>
- **核对范围：** 已通读 v2 HTML 全文 §§I–V、图 1–5、表 I–III 及参考文献，并与官方项目页及 `BAAI-AETHER/WBI-Arena` 仓库 README 交叉核对。
- **通读：** 已完成
- **开源状态：** 宣称将开源 / 截至入库日未发布（§V 声明 "We will release the WBI-Arena suite publicly"，截至 2026-12-24，`https://github.com/BAAI-AETHER/WBI-Arena` 仅托管项目静态网页、PDF 与 BibTeX，`BAAI-AETHER/ThorArena` 为同名旧仓库占位/无主干文件列表，未见可执行基准套件、600 条运动—力序列或评测脚本下载）。
- **对应知识页：** [WBI-Arena](../../wiki/entities/paper-wbi-arena.md)

## 核对摘要

- **双模统一框架（§III）：** 在 Unitree G1 上耦合两种互补评测模式：(1) **Reference-driven force replay（mjlab，5 ms 物理步 / 20 ms 控制周期）**：回放 6 类任务共 600 条同步人类运动—双手三维力序列（PICO 4 Ultra + 力传感钩 90 Hz 采集、GMR 重定向、统一重采样至 50 Hz），支持力幅缩放 $\alpha \in \{0, 0.25, 0.5, 0.75, 1, 1.25\}$ 与时序扰动（圆周平移、0.5 s 块打乱、逐帧打乱），用 13 关键点按力分位（33/66%）加权 RMSE（权重 0.2/0.3/0.5）与存活比例计算 FATS（式 2–3）。(2) **Goal-driven closed-loop evaluation（Isaac Lab，5 ms 物理步 / 20 ms WBC 周期）**：4 类分层物理难度任务（摆箱 0.25/1/4 kg、推车 10/50/140 kg、按泵 120/300/500 N/m + 10 N 预载、拉车 25/50/110 kg），高层策略接收语言指令 + 前视 RGB + 64-D 本体，输出 $K \times 40$ 动作块，经适配器送给 WBC，逐步记录接触与物体运动并计算联合成功回合的成对胜率（完成时间、正关节功、指令加速度 RMS）。
- **关键实验发现（§IV）：**
  - **回放排名（表 I，$\alpha=1$ 六任务均值）：** THOR2 81.70 > TWIST2 73.79 > GMT 70.87 > SONIC 69.89（推椅任务差距最大：76.84 vs. 49.65，27.19 分）。$\alpha=1.25$ 时 THOR2 保留 95.0% 无载分，SONIC 仅 83.0%。
  - **时序结构效应（§IV-B）：** 在相同力幅分布下，$\pm 0.25/\pm 0.50\text{ s}$ 圆周平移几乎不改变 FATS（74.15–74.22 vs. 74.13），但 0.5 s 块打乱与逐帧打乱分别将平均 FATS 虚高至 75.65 与 76.51（高力 RMSE 从 42.66 mm 降至 38.86 mm，存活比例从 95.3% 升至 97.3%）。
  - **闭环评测与排名反转（表 II，10,080 回合，总成功 2,497 = 24.8%）：** 7 类策略（$\pi_{0.5}$、GR00T N1.7、GigaWorld-Policy、Fast-WAM、LingBot-VLA 2.0、InternVLA-A1.5、Xiaomi-Robotics-1）× 2 WBC × 4 任务 × 3 难度 × 60 留出场景。THOR2 在 10/12 个任务–难度组合上聚合成功率更高（如 140 kg 推车 Xiaomi-Robotics-1 73.3% vs. SONIC 1.7%；500 N/m 按泵 GigaWorld-Policy 71.7% vs. 26.7%；110 kg 拉车 Xiaomi-Robotics-1 55.0% vs. 13.3%），但**在摆箱 0.25 kg（51.0% vs. 16.9%）和 1 kg（35.7% vs. 9.5%）上全部 7 类策略在 SONIC 上成功率更高**，证明固定载荷回放排名不能无条件外推至闭环部署。
  - **过程级瓶颈（§IV-D，表 III）：** 4 kg 摆箱在 SONIC 上 377/420 回合建立双臂接触，但中位峰值抬升仅 0.98 cm（0% 成功）；0.25 kg 摆箱 THOR2 接触率低（51.4% vs. 88.6%）且抬升后运送完成率也较低（38.8% vs. 65.3%）；按泵失败集中于 <1 cm 行程（86.4–94.5%），拉车失败集中于 <2 cm（74.9–80.4%）；140 kg 推车 Fast-WAM 在 THOR2 下 17/60 保持抓握推动 >0.5 m（15/17 完成），SONIC 为 0/60。
- **局限（§V）：** 全部评测在仿真（mjlab / Isaac Lab）中进行，真机人形平台扩展留作未来工作；套件尚未公开发布。

# 基于近端策略优化的四足机器人复杂地形行走

> 来源归档：微信公众号技术解读与本机推理演示（二手资料，非原始论文）

- **标题：** 基于近端策略优化的四足机器人复杂地形行走
- **公众号 / 作者：** 古月居 / Spgroc
- **发布时间：** 微信公众号 `2026-12-27 17:20`（页眉标注 Original）；「阅读原文」指向古月居主站 `2026-09-28` 原发页
- **类型：** blog
- **微信链接：** <https://mp.weixin.qq.com/s/qgoYJXZjwa5XcOzdI6aXjg>
- **主站原发链接：** <https://www.guyuehome.com/detail?id=2103756885124476929>
- **入库日期：** 2026-12-27
- **核对范围：** 经 Orca 内置浏览器完整读取微信正文（标题、公众号、作者、发布时间、第 1–7 节及参考文献 7 条）与古月居主站同题页面（提取全部 5 张 HTML 表格与 84 处公式，补全微信页图片化公式/表格）；同步直接核对 `export.arxiv.org` API（`1707.06347v2`、`1506.02438v6`、`2109.11978v3`、`2010.11251v1`）、`isaac-sim/IsaacLab`（`v2.3.2` 全套 Go2 任务与底层源码及与 `v2.1.0` 的 diff、`v3.1.0` 文件路径）、`leggedrobotics/rsl_rl` `v3.1.2`（`ppo.py`）、`Chinmay-Prashanth/go2-locomotion-rl`（目录树、`README.md`、`THIRD_PARTY_NOTICES.md`、`scripts/`、`patches/`）及宇树 Go2 电机规格公开资料。未下载 Omniverse Nucleus 预训练权重，未复现作者本机 RTX 5070 推理录屏实验。
- **通读：** 已完成
- **版权说明：** 本文为公众号技术解读与主站原发稿，本归档仅提炼结构化要点与一手核对结论，不转存原文全文、插图与动图。
- **查重与组织说明：** 微信文章所引 4 篇基础论文（PPO、GAE、Rudin 2021、Lee 2020）以及 Isaac Lab / RSL-RL / `Isaac-Velocity-Rough-Unitree-Go2-v0` 任务均已在库内有独立 `wiki/` 页且健康度 3/3；`Chinmay-Prashanth/go2-locomotion-rl` 为 0 star、3 个脚本 + 1 个相机补丁的个人录屏复现仓，不另建独立 `wiki/entities/` 节点。本次归档补齐公众号解读来源与一手核对勘误，并将 `isaac-lab-default-environments.md` 挂载至 RL 运动控制纵深路线 Stage 2。

## 文章主线（提炼）

1. **MDP 建模（§1）：** 将四足行走建模为部分可观测 MDP（物理步长 5 ms、控制周期 20 ms / 50 Hz、回合上限 20 s）。策略观测 235 维：机体系线速度（3）、角速度（3）、重力投影（3）、速度指令 $(v_x, v_y, \omega_z)$（3）、关节角相对默认姿态偏移（12）、关节角速度（12）、上一步动作（12）及以机体为中心偏航对齐的 `1.6 m × 1.0 m`（0.1 m 分辨率、17×11）高度扫描（187，减去 0.5 m 偏置并截断到 `[-1, 1]`）。动作为 12 维相对默认姿态的关节位置目标（`scale = 0.25`）。
2. **PD 环与直流电机饱和（§2）：** 关节位置目标经理想 PD 控制律（$k_p = 25\ \mathrm{N\cdot m/rad}$、$k_d = 0.5\ \mathrm{N\cdot m\cdot s/rad}$）计算目标力矩，再按四象限直流电机扭矩–速度包络（堵转/连续 `23.5 N·m`、空载 `30 rad/s`）线性退饱和截断。
3. **PPO 与 GAE（§3）：** 按 `rsl_rl` 配方训练 1500 轮（4096 并行环境、每环境 24 步、4 mini-batch、5 epoch、$\gamma=0.99$、$\lambda=0.95$、$\varepsilon=0.2$、`entropy_coef=0.01`、`value_loss_coef=1.0`、`max_grad_norm=1.0`、初始学习率 `1e-3`、KL 目标 `0.01`、自适应学习率区间 `[1e-5, 1e-2]`、actor/critic `[512, 256, 128]` ELU）。
4. **奖励函数（§4）：** 指数核线速度跟踪（`+1.5`，$\sigma^2=0.25$）与偏航角速度跟踪（`+0.75`）为主任务项；`feet_air_time`（`+0.01`，阈值 `0.5 s`）塑造步态；五项惩罚抑制竖直速度（`-2.0`）、横滚俯仰角速度（`-0.05`）、关节力矩（`-2e-4`）、关节加速度（`-2.5e-7`）与动作变化率（`-0.01`）；回合终止为 20 s 超时或 `base` 触地。
5. **域随机化与粗糙地形课程（§5）：** 程序化生成器含 6 类地形（上/下金字塔台阶各 0.2、随机方块阵 0.2、随机粗糙高度场 0.2、上/下斜坡各 0.1），Go2 缩放方块高度至 `0.025–0.1 m`、粗糙噪声至 `0.01–0.06 m`，训练网格 10 行难度按水平位移判据晋升/降级；开局叠加基座质量扰动 `[-1, +3] kg`，关闭训练中途推扰事件；预训练权重记录迭代序号 1499，actor 为 `235→512→256→128→12`。
6. **作者本机实验（§6，非官方基准）：** 在 RTX 5070（8 GB）无头离屏环境下运行 `Isaac Sim 5.1.0 + Isaac Lab 2.3.2 + rsl-rl 5.0.1`、固定种子 42，录制 7 个镜头（100 台同屏、加减速与倒退、连续方向切换、PLAY 最高档方块阵、训练分布外三次机体系速度脉冲推扰、速度跟踪滚动曲线与定量统计）。表 5 报告：前进 MAE `0.058 m/s`（0.4/0.8 m/s 段）、侧移误差 `0.031 m/s`（0.5 m/s 段）、转向平均输出 `0.65 rad/s`（指令 `0.9 rad/s`）、三次脉冲恢复时间 `0.42 / 1.78 / 0.64 s`、峰值横滚角 `4.5° / 9.5° / 6.6°`、全程约 92 s 零摔倒（机座最低 `0.27 m`）。

## 一手来源核对与差异记录（2026-12-27 实测）

| 项目 | 公众号 / 主站表述 | 一手来源核对结论 | 核对依据 |
|---|---|---|---|
| **发布时间双源差异** | 微信页显示 `2026-12-27 17:20`（Original） | 古月居主站「阅读原文」页面原发于 **`2026-09-28`**，微信稿为同作者后续同步/重发 | 微信页与 `guyuehome.com/detail?id=2103756885124476929` |
| **非对称 Critic 观测（§1.2 偏差）** | 「训练配置中另有一组仅评价网络可见的额外观测量……部署时不需要任何特权信息」 | **与源码不符。** `IsaacLab v2.3.2`（及 `v2.1.0`）的 `velocity_env_cfg.py` `ObservationsCfg` **仅定义 `policy: PolicyCfg` 一组观测**，`rough_env_cfg.py` 未添加 `critic` 组；`rsl_rl` 下 actor 与 critic 共用同一 235 维观测（对称 Actor-Critic） | `IsaacLab v2.3.2` `velocity_env_cfg.py` L116–L146、`config/go2/rough_env_cfg.py` |
| **质心随机化 `base_com`（§5.1 偏差）** | 「开局时……质心位置在 ±5 cm 内偏移」 | **与 `v2.3.2` 源码不符。** 父类 `velocity_env_cfg.py` 有 `±5 cm / ±1 cm` 质心随机化，但 `v2.3.2` 的 `UnitreeGo2RoughEnvCfg` 显式设为 **`self.events.base_com = None`**（注：`v2.1.0` 曾未置 `None` 而继承父类，两版本差异仅此一行及版权头） | `IsaacLab` `v2.1.0` vs `v2.3.2` `config/go2/rough_env_cfg.py` diff |
| **关节重置随机化与初速（§5.1 偏差）** | 「关节角按默认姿态缩放重置」 | **与源码不符。** Go2 子类将 `reset_robot_joints.params["position_range"]` 覆写为 **`(1.0, 1.0)`**（固定默认姿态，无缩放），并将 `reset_base.params["velocity_range"]` 六轴全置 **`(0.0, 0.0)`**（零初速），覆盖了父类的 `(0.5, 1.5)` 与 `(-0.5, 0.5)` | `IsaacLab v2.3.2` `config/go2/rough_env_cfg.py` L37–L48 |
| **地面摩擦随机化（§5.1 偏差）** | 「地面静摩擦与动摩擦按桶采样重设」 | **实际未随机化。** 父类 `physics_material` 虽设 `num_buckets=64`，但 `static_friction_range=(0.8, 0.8)`、`dynamic_friction_range=(0.6, 0.6)` 上下界相等，采样值为常量 | `IsaacLab v2.3.2` `velocity_env_cfg.py` L157–L165 |
| **未提及的子类关闭项** | 仅提关闭 `push_robot` | `UnitreeGo2RoughEnvCfg` 除 `push_robot = None` 外，还将父类对 `.*THIGH` 的 `undesired_contacts`（`-1.0`）置为 `None`；`base_mass`（`[-1, +3] kg`）与文中一致 | `IsaacLab v2.3.2` `config/go2/rough_env_cfg.py` L33–L54 |
| **PPO 总目标符号（式 11 偏差）** | $L(\theta,\phi)=L^{\mathrm{CLIP}}(\theta)+c_v L^V(\phi)-c_e\mathbb{H}[\pi_\theta]$ | **正负号混用。** 式 11 把需最大化的 $+L^{\mathrm{CLIP}}$ 与需最小化的 $+c_v L^V - c_e\mathbb{H}$ 写在同一目标中；`rsl_rl` `ppo.py` 实际最小化 `loss = surrogate_loss + value_loss_coef * value_loss - entropy_coef * entropy`（其中 `surrogate_loss = torch.max(-A*r, -A*clip(r)).mean()`） | `leggedrobotics/rsl_rl` `v3.1.2` `rsl_rl/algorithms/ppo.py` L295–L313 |
| **`feet_air_time` 置零条件（§4 细微偏差）** | 「指令速度范数低于 0.1 m/s 时整体置零」 | 源码为 `torch.norm(command[:, :2], dim=1) > 0.1`，**仅判水平线速度二维范数**，不含偏航角速度分量 $\omega_z$（课程降级同理取 `command[:, :2]`） | `IsaacLab v2.3.2` `velocity/mdp/rewards.py` L44、`curriculums.py` L52 |
| **`rsl-rl` 版本记录差异（§6.1 / 表 4）** | 报告环境为 `Isaac Lab 2.3.2 + rsl-rl 5.0.1` | `IsaacLab v2.3.2` 官方 `source/isaaclab_rl/setup.py` 钉定 **`rsl-rl-lib==3.1.2`**（截至 2026-12 `rsl_rl` 最新 release 已达 `v6.1.0`）；文中 `5.0.1` 应为作者本地覆盖版本或笔误 | `IsaacLab v2.3.2` `source/isaaclab_rl/setup.py` |
| **电机力矩口径与 PLAY 难度档号** | `DCMotor` 堵转 `23.5 N·m`、空载 `30 rad/s`；图 10 称「难度等级 4（最高档）」 | **与源码一致，但须区分口径。** `UNITREE_GO2_CFG` 确为 `effort_limit=23.5, saturation_effort=23.5, velocity_limit=30.0, stiffness=25.0, damping=0.5`；宇树官方整机峰值标称约 `45 N·m`（指较大关节），`23.7 N·m` 为 `GO-M8010-6` 单电机参数。PLAY 环境 `num_rows=5`（0–4 档），与训练环境 `num_rows=10`（0–9 档）档号不同 | `IsaacLab v2.3.2` `unitree.py` L170–L178、`rough_env_cfg.py` L75–L78 |
| **选题参考仓版本差异（文献 6）** | 引用 `Chinmay-Prashanth/go2-locomotion-rl` | 该仓基于 **Isaac Sim 4.5 + Isaac Lab v2.1.0**（32 并行环境录屏），非文章使用的 Isaac Sim 5.1.0 + v2.3.2 | `Chinmay-Prashanth/go2-locomotion-rl` `README.md`、`THIRD_PARTY_NOTICES.md` |
| **本机 RTX 5070 定量指标（表 5）** | MAE `0.058 m/s`、推扰恢复 `0.42/1.78/0.64 s`、零摔倒 | **未独立复现。** 系作者单机单种子（seed=42）仿真录屏测量，不代表官方基准或真机 Sim2Real 性能 | 公众号 §6 / 主站表 5 |

> **附注（Isaac Lab 版本迁移）：** 截至 `v3.1.0`，Go2 粗糙地形任务配置已从 `manager_based/locomotion/velocity/config/go2/` 迁移至 `source/isaaclab_tasks/isaaclab_tasks/core/velocity/config/go2/rough_env_cfg.py`（核对可见 `self.rewards.undesired_contacts = None`）。

## 所引一手资料与开放状态核查（2026-12-27）

| 资料 | 一手链接 / 版本 | 开源 / 查重状态 |
|---|---|---|
| PPO 论文 | [arXiv:1707.06347v2](https://arxiv.org/abs/1707.06347)（John Schulman 等 5 人，2017） | 已有独立实体页与方法页 |
| GAE 论文 | [arXiv:1506.02438v6](https://arxiv.org/abs/1506.02438)（ICLR 2016，John Schulman 等 5 人） | 已有方法页 |
| Learning to Walk in Minutes | [arXiv:2109.11978v3](https://arxiv.org/abs/2109.11978)（CoRL 2021，Nikita Rudin 等 4 人） | 已有独立实体页 |
| Learning Quadrupedal Locomotion over Challenging Terrain | [arXiv:2010.11251v1](https://arxiv.org/abs/2010.11251)（Science Robotics 2020，Joonho Lee 等 5 人） | 已有独立实体页 |
| NVIDIA Isaac Lab（`Isaac-Velocity-Rough-Unitree-Go2-v0`） | [isaac-sim/IsaacLab](https://github.com/isaac-sim/IsaacLab)（8,974 stars，最近推送 `2026-12-25`；核心 BSD-3-Clause，GitHub 标 `NOASSERTION`） | **已开源**；预训练权重经 `get_published_pretrained_checkpoint` 从 Omniverse Nucleus 按需下载，仓内不附带权重 |
| `rsl_rl` 训练后端 | [leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl)（BSD-3-Clause，最新 `v6.1.0`；Isaac Lab `v2.3.2` 钉定 `v3.1.2`） | **已开源**（库内已有独立实体页） |
| 选题参考实验仓 | [Chinmay-Prashanth/go2-locomotion-rl](https://github.com/Chinmay-Prashanth/go2-locomotion-rl)（BSD-3-Clause，0 stars，无 description，最后推送 `2026-07-07`） | **已开源**（含 3 个脚本、`isaaclab_play_camera.patch` 与 1 段演示视频；不含机器人资产与权重） |
| Unitree Go2 官网 | <https://www.unitree.com/go2> | 商用硬件资料页（非开源论文） |

## 局限与说明

- 本篇属单环境仿真演示与算法串联解读，**无真机 Sim2Real 实验**；文末亦提醒推扰为训练分布外测试、航向无闭环会慢漂。
- 预训练权重从 Omniverse Nucleus 拉取，仓库未固化权重哈希或训练日志；本地复现时若 `IsaacLab` 版本不同（如 `v2.1.0` vs `v2.3.2`），`base_com` 等环境配置与 `rsl-rl-lib` 版本可能出现细微差异。
- `Chinmay-Prashanth/go2-locomotion-rl` 依赖已较旧的 Isaac Sim 4.5 + Isaac Lab v2.1.0，仅适合参考其 `VIEWER_*` 跟随相机补丁与录屏命令。

## 对 wiki / sources 的映射

- [PPO 论文归档](../papers/ppo_reading_arxiv_1707_06347.md) / [PPO 实体页](../../wiki/entities/paper-proximal-policy-optimization.md) / [PPO 方法页](../../wiki/methods/ppo.md)
- [GAE 论文归档](../papers/gae_reading_arxiv_1506_02438.md) / [GAE 方法页](../../wiki/methods/gae.md)
- [Learning to Walk in Minutes 归档](../papers/learning_to_walk_in_minutes_reading_arxiv_2109_11978.md) / [实体页](../../wiki/entities/paper-anymal-walk-minutes-parallel-drl.md)
- [Learning Quadrupedal Locomotion over Challenging Terrain 归档](../papers/learning_quadrupedal_locomotion_challenging_terrain_arxiv_2010_11251.md) / [实体页](../../wiki/entities/paper-notebook-learning-quadrupedal-locomotion-over-challenging.md)
- [Isaac Lab 仓库归档](../repos/isaac_lab.md) / [Isaac Lab 实体页](../../wiki/entities/isaac-lab.md)
- [Isaac Lab 默认环境清单归档](../repos/isaac_lab_environments.md) / [Isaac Lab 默认环境清单](../../wiki/entities/isaac-lab-default-environments.md)
- [RSL-RL 实体页](../../wiki/entities/rsl-rl.md)

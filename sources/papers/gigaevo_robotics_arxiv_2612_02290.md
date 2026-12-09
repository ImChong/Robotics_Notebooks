# GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots

- **原文：** [arXiv v2](https://arxiv.org/abs/2612.02290v2) · [PDF](https://arxiv.org/pdf/2612.02290v2) · [HTML](https://arxiv.org/html/2612.02290v2)。2026-12-01 首次提交，12-07 修订。
- **作者与机构：** Egor Cherepanov、Nikita Kachaev、Aleksandr Ermakov、Aleksei Staroverov、Anatoly Onishchenko 等；论文列 AXXX、MIRAI、NUST MISIS、Lomonosov Moscow State University。
- **项目与代码：** [作者项目站](https://gigaevo-robotics.com/) · [官方实现固定提交 a17e222](https://github.com/CognitiveAISystems/GigaEvo-Robotics/tree/a17e222944011e20b37cdd7582ddb680a3fd27e1)。
- **核对范围：** 2026-12-09 核对正文 §§1–6、图 1–2、成对准入与库复用规则、实机和分布迁移实验；附录 A–G 核对 benchmark 口径、开发面板、实机示范、实现细节与挑战赛来源。源码核对 launcher、paired verdict、运行产物、技能登记、PointMassReach 配置及许可。
- **通读：** 已完成
- **开放状态：** 主仓 MIT；捆绑组件依各自 LICENSES／NOTICE。仓库提供多套任务定义、profile、协调器和工作节点接口以及规划器与证据入口，不等于所有 benchmark 的资产、外部模型或真机环境均一键可用。未运行演化、仿真评测或真机。

## 原文证据与映射

- §§3.1–3.4、附录 F：运行期可用感知与诊断侧真值隔离；在相同场景键上比较父子程序后再竞争档案单元；可迁移产物分技能、洞见、完整规划器。
- §4.1、表 1 与附录 B：摘要求注明 14 项表列任务平均 Q-score 0.689；任务筛选和源初始化不同，指标是目标条件满足比例，且来自开发面板。
- §§4.3–4.6、附录 A/D/E：家庭物理任务分别报告完整任务与包裹数；公共记忆基准和 Plus 单示范分布显著不同；SO-101 成功片段不能视为物理成功率。对应 [GigaEvo-Robotics 详情](../../wiki/entities/paper-gigaevo-robotics.md)。

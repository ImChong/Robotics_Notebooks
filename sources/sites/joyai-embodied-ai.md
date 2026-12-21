# 京东探索研究院 · Embodied AI

- **团队：** [京东探索研究院（Joy Future Academy）具身智能团队](https://research.joyai.com/team/embodied-ai)
- **类型：** 官方研究主页与技术说明
- **版本：** 2026-12-21 中文站快照。团队页未标首发日。
- **核对范围：** 浏览器通读团队介绍、最新进展、精选论文和页脚，逐项核对三个技术页的正文与资源链接。另读 JoyAI-RA 0.5 项目页、京东云 JoyAI-Sim 评测教程全文及其脚本示例。各论文版本与原文核查见下表所链接的独立归档。
- **通读：** 已完成
- **成立年份依据：** [京东投资者关系 · 创始人简介](https://ir.jd.com/zh-hans/management/liuqiangdong)明确记载 2004 年创立 JD.com。此处按公司排序，[集团大事记](https://corporate.jd.com/static/pdf/Corporate%20Social%20Responsibility%20Report.pdf#page=4)另记 1998 年线下业务起点。两者均不能用于推定研究组成立时间。

## 主页与论文的对应关系

官网「最新进展」有三个技术页。「精选论文」另含两篇导航研究。下表按 arXiv 首版提交日排列，保留官网展示月份与论文修订的差别。

| 首版 | 官网入口 | 论文与版本依据 |
|---|---|---|
| 2026-04-19 | [Dual-Anchoring 联合研究](./dual-anchoring.md)，团队页标 2026/6 | [2604.17473](https://arxiv.org/abs/2604.17473) 于 6 月 23 日修订至 v4，见[论文与会议补充材料](../papers/dual-anchoring-arxiv-2604-17473.md) |
| 2026-04-22 | [JoyAI-RA](https://research.joyai.com/joyai-ra) 的「技术报告」指向 0.1 | [2604.20100](https://arxiv.org/abs/2604.20100) 于 4 月 23 日修订至 v2，见[动作空间与训练阶段](../papers/joyai-ra-01-arxiv-2604-20100.md) |
| 2026-04-26 | [EgoLive](https://research.joyai.com/egolive) | [2604.23570](https://arxiv.org/abs/2604.23570) v1，[数据采集与精度实验](../papers/ego_survey_02_egolive.md) |
| 2026-06-15 | [JoyAI-Sim](https://research.joyai.com/joyai-sim) | [2606.16776](https://arxiv.org/abs/2606.16776) 初稿名 DataLadder，见[7 月 15 日 v3 归档](../papers/joyai-sim-arxiv-2606-16776.md) |
| 2026-07-15 | [JOP-VLN](./jop-vln.md) | [2607.13461](https://arxiv.org/abs/2607.13461) v1，[三阶段训练与消融](../papers/jop-vln-arxiv-2607-13461.md) |

**同系列补充**。京东 JoyAI-RA 团队于 2026-08-06 提交 [JoyAI-RA 0.5](https://arxiv.org/abs/2608.05674)。这是另有[项目页](./joyai-ra-05-github-io.md)与[论文](../papers/joyai_ra_05_arxiv_2608_05674.md)的后续工作，官网上述五条精选未单列。

## 资源核查

- **代码与权重：** 京东的 JoyAI-RA 技术页展示多源数据、视觉语言骨干与动作专家，链接论文。[0.1 展示站配置](https://joyai-ra.github.io/site.config.js)中 Code 和 ModelScope 地址为空，Datasets 指向[京东云](https://robotdata.jdcloud.com/)。[0.5 项目页](https://joyai-ra-05.github.io/)也仅提供报告和数据平台入口。两个版本均未见公开训练实现或权重。
- **数据集：** [EgoLive 入口核查](./egolive.md)显示「模型下载」实际指向京东云数据商城，需要登录。技术页的 1,680 小时、65,866 段、346 个任务对应原始数据集。0.5 报告使用的自采人类视频规模另计。
- **仿真：** [项目站](./joyai-sim.md)提供[遥操作体验](https://joyai-labs.jd.com/sim-showroom/)和云服务说明。[京东云评测教程](https://docs.jdcloud.com/cn/jdaip/JoyAI-Sim-evaluation-practice)（2026-09-08）要求在 Notebook 中挂载评测资产，运行 `/mnt/joysim_runtime/quick_start.sh`。默认示例用 LDA-1B，另有更换兼容 StarVLA 接口模型的说明。教程展示的 JoyAI-RA 输出视频不代表其权重随示例分发。未开通云资源，未获取挂载目录中的完整程序。
- **导航：** [Dual-Anchoring](./dual-anchoring.md) 承诺公开代码与标注数据，[JOP-VLN 的仓库](./jop-vln.md)只有项目展示材料。核查时两者均未见可运行的官方导航实现。

## 对 wiki 的映射

- [京东探索研究院具身智能团队](../../wiki/entities/joyai.md)
- [公司技术路线对照](../../wiki/comparisons/robot-foundation-model-company-paths-2026.md)

# A Survey on Vision-Language-Action Models for Embodied AI

- **标题：** A Survey on Vision-Language-Action Models for Embodied AI
- **作者：** Yueen Ma、Zixing Song、Yuzheng Zhuang、Jianye Hao、Irwin King（通讯作者）。
- **机构（v8 PDF 首页）：** 香港中文大学（The Chinese University of Hong Kong：Yueen Ma、Irwin King）；布里斯托大学（University of Bristol：Zixing Song）；华为诺亚方舟实验室（Huawei Noah's Ark Laboratory：Yuzheng Zhuang、Jianye Hao）。注：官方 `Awesome-VLA` README 仍将 Zixing Song 标为 CUHK，本库以 v8 论文 PDF 首页为准。
- **原文：** [arXiv:2405.14093v8](https://arxiv.org/pdf/2405.14093v8)（[摘要页](https://arxiv.org/abs/2405.14093)），2026-05-01，54 页，786 篇参考文献，表 I–VIII，附录 A–E。
- **期刊发表：** IEEE Transactions on Neural Networks and Learning Systems (TNNLS), vol. 37, no. 7, pp. 3031–3051, Jul. 2026；[DOI: 10.1109/TNNLS.2025.3650584](https://doi.org/10.1109/TNNLS.2025.3650584)（Crossref 核验；arXiv 页面当前 journal reference 仍标 `Early Access, 2026`）。
- **版本时间线：** v1 `2024-05-23` → v2 `2024-11-28` → v3 `2025-03-03` → v4 `2025-03-04` → v5 `2025-08-31` → v6 `2026-01-19` → v7 `2026-02-04` → v8 `2026-05-01`（2024 年为 v1 提交时间，非此版日期）。
- **分类与编号：** cs.RO（主）、cs.CL、cs.CV；MSC 68T40 / 68T45 / 68T50 / 68T07；ACM I.2.9 / I.2.10 / I.2.7 / I.2.6；arXiv DOI `10.48550/arXiv.2405.14093`。
- **通读：** 已完成
- **核对范围：** v8 §§I–VII 与附录 A–E：图示分类（Fig. 1–6）、组件与低层控制策略（§III，表 I–III）、整体式和模块式高层规划器（§IV，表 IV）、数据和评测资源（§V，表 V–VII）、开放挑战与未来方向（§VI a–i）、结论（§VII）与附录增补（背景/单模/VLM 表 VIII/补充文献）。PDF SHA-256 `8f8419e0ec4e0dae9a8ec649db463159cb628359194c6a09223f31e873d35a00`（2026-12-24 复核一致）。
- **配套材料 / 开源状态：** arXiv `Comments` 字段标注项目主页为 [yueen-ma/Awesome-VLA](https://github.com/yueen-ma/Awesome-VLA)（2026-12-24 核查顶层内容为 `README.md`、`how-to-PR.md`、`imgs/`、`data/institute_abbr.json`、`data/vla_models.json`）。该仓是作者维护的文献清单与元数据索引（README 挂 `CC BY 4.0` 徽标，GitHub 仓库根目录无独立 `LICENSE` 文件、API `license: null`），**不含可运行的训练/推理/评测代码或模型权重**；综述本身未统一重跑引用模型。

## 原文结构与图表核对（v8）

| 章节 | 覆盖内容 | 对应图表 |
|---|---|---|
| §I–§II | 具身智能定位、贡献（综述/分类/资源/方向）、MDP/POMDP 与语言条件策略 $\pi(a_t \mid p, s_{\le t}, a_{<t})$ | Fig. 1（通用 VLA 架构）、Fig. 3（VLA 分类树） |
| §III-A | VLA 组件：RL、PVR、视频表征、动力学学习、世界模型（LLM 诱导 / 视觉）、推理、Policy Steering 与优缺点 | Table I（PVR）、Table II（动力学学习方法） |
| §III-B | 低层控制策略：非 Transformer、Transformer、多模态指令、3D 视觉、扩散、3D+扩散、运动规划、点位动作、LVLA 与优缺点（含 RT 系列、LVLA vs 广义 VLA、Scaling Laws） | Fig. 5（代表架构）、Table III（低层控制策略） |
| §IV | 高层任务规划器 $\pi_\phi$：整体式（End-to-End / 3D Vision / Grounded）、模块式（语言接口 / 代码接口）与优缺点 | Fig. 6（LLM 接多模态模块方式）、Table IV（高层任务规划器） |
| §V | 数据与基准：真机数据/基准、仿真器与仿真基准、自动数据采集、人类数据、任务规划基准、EQA 基准 | Table V（具身数据集）、Table VI（仿真器与基准）、Table VII（8 个 EQA 基准） |
| §VI | 开放挑战与未来方向（a–i）：安全优先、数据集与基准、基础模型与泛化、多模态、长程框架、实时响应、多智能体、伦理社会影响、应用场景 | — |
| §VII | 结论（总结 LVLA 与广义 VLA 统一综述框架） | — |
| 附录 A–E | 背景综述（单模/VLM 扩展版）、补充相关工作、额外 VLA 相关工作 | Table VIII（VLM 对比） |

## 表 VII（EQA 基准）口径核对

Table VII 收录 8 个基准：`EQA`、`IQUAD`、`MT-EQA`、`MP3D-EQA`（前 4 个 `Explore: ✓`、指标 `Accuracy`），以及 `EgoVQA`、`EgoTaskQA`、`EQA-MX`、`OpenEQA`（后 4 个 `Explore: ✗`；前三者 `Accuracy`，仅 `OpenEQA` 使用开放答案 + `LLM Score`）。各基准的探索前提、反馈来源与评分函数不统一，数值不可直接横向比较。

## 与本库关系

- 升格实体详情页：[`wiki/entities/paper-vla-survey-embodied.md`](../../wiki/entities/paper-vla-survey-embodied.md)
- 历史策展入口归档：[`sources/papers/hmi_p071_vla-survey-embodied.md`](./hmi_p071_vla-survey-embodied.md)

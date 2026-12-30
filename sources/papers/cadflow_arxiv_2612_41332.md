# CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows

- **类型：** paper
- **标题：** CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows
- **作者：** Yuchi Wang, Xinyu Fang, Rongyao Fang, Tiancheng Gu, Weihao Yu, Xilin Wei, Yizhou Wang, Dayiheng Liu, Hongsheng Li, Shuai Bai
- **机构：** MMLab, CUHK；Alibaba Token Foundry；Zhejiang University；University of Sydney；Chinese University of Hong Kong；Fudan University
- **arXiv：** <https://arxiv.org/abs/2612.41332>（v1，2026-12-24，cs.CL）
- **HTML 全文：** <https://arxiv.org/html/2612.41332v1>
- **项目页：** <https://cadflowbench.github.io/>（[站点归档](../sites/cadflowbench.md)）
- **代码：** <https://github.com/wangyuchi369/CADFlow_Bench>（MIT，[仓库归档](../repos/cadflow-bench.md)）
- **数据集：** <https://huggingface.co/datasets/YuchiWang/CADFlow_Bench>（CC BY 4.0，130 任务 / 5,173 准则）
- **入库日期：** 2026-12-31
- **核对范围：** 已通读 arXiv:2612.41332v1 完整 HTML 全文（摘要、§1–§6 正文、Table 1–3、Fig. 1–4 文字说明、Appendix A–D 及 Table 4–8）；同步核对官方 GitHub `wangyuchi369/CADFlow_Bench`（commit `968b13a`）的 `README.md`、`examples/evaluate.py`、`cadflow/cli.py`、`cadflow/evaluate.py`、`cadflow/mcp.py` 与 `cadflow/scoring/programmatic.py`。
- **通读：** 已完成
- **一句话说明：** 跨机械、建筑、土木、厂房布局与电路/PCB 五大领域的 130 项原生 CAD 工作流基准，结合程序化硬校验与独立裁判智能体双轨评分，揭示前沿多模态模型在长程装配、交付与制造约束上仍有显著缺口。

## 核心论文摘录

1. **任务设计与规模（§3, Appendix A.1–A.2）：**
   - 130 项专业 CAD 委托任务，覆盖 5 领域 22 子域：机械与产品设计（63）、建筑与室内（28）、土木工程（14）、厂房与设施布局（13）、电路与 PCB 设计（12）。中英文各 65 题；118 题使用 **FreeCAD v1.1.3**，12 题使用 **KiCad 9**。
   - 119/130 题附带多模态辅助资料（43 题含既有原生 CAD 工程 `.FCStd`/KiCad，41 题技术说明，38 题标注图/工程图，36 题表格，32 题 JSON，14 题 PDF，12 题专用 ECAD 符号与封装库）。
   - 采用逆向配置矩阵采样（拒绝不合理组合）+ 围绕核心设计变更 $\delta_t$ 的专家修订需求书，确保上游决策约束下游步骤。
   - **对 wiki 的映射：** [CADFlow 实体页](../../wiki/entities/paper-cadflow.md) · [Text-to-CAD](../../wiki/concepts/text-to-cad.md)

2. **双轨评测与层次化计分（§4, Appendix A.3, B.2）：**
   - 5,173 条私有检查项（每题 17–78 条，中位 35）：**Fun.** 3,867 条（聚合为 1,085 个合取功能单元，`{0,1}`，单元内须全部通过）、**Eng.** 638 条与 **Vis.** 668 条（均按 0–3 锚定量表评分）。
   - 执行轨道：340 条确定性项走程序化硬检查（项目可读性、非空与显式几何/EDA 约束），其余 4,833 条由隔离环境中的独立 **GPT-6 Astra** 裁判智能体（6h / 300 轮上限）复制工作副本做原生参数与干涉检验。
   - 单题总分采用**乘性耦合**：$S_t = \frac{S_t^{\textit{Fun.}}}{100} \cdot \frac{S_t^{\textit{Eng.}} + S_t^{\textit{Vis.}}}{2}$；关键项（critical）失格将对应维度封顶 60。
   - **对 wiki 的映射：** [CADFlow 实体页](../../wiki/entities/paper-cadflow.md)

3. **主实验与人类一致性（§5.2–5.3, Table 1, Table 3, Appendix C.1–C.5）：**
   - 12 个前沿模型（Codex CLI v0.153.4 / Claude Code v2.1.263，12h / 500 轮）：**GPT-6 Astra** 最高 **71.93**（Fun. 94.42 / Eng. 77.52 / Vis. 74.47，9.12M tokens），**GPT-6.1 Sol** 69.22，**Claude Opus 5.5** 66.11（44.37M tokens，约为 Astra 的 4.9×），**Claude Fable 5.1** 52.42，其余 8 个模型均低于 50（最低 Seed2.1 Pro 11.67）。
   - 能力拆解：Geometry & Layout 单元通过率 80.7%，而 Assembly & Connections 59.7%、Project Files & Exports 55.3%、Manufacturing & Maintenance 50.3%。
   - 领域均值：Circuits & PCB 45.7、Plant & Facility 41.3、Civil 41.1、Architecture 40.6（均极具挑战）。
   - 人类一致性（10 位 CAD 专家评 100 份交付物）：整体评分 Pearson $r$ 专家间 0.92、裁判-专家 0.74（Table 5 精确值 0.743）；裁判自身 3 次重复 $\rho = 0.97$、MAD = 1.35。
   - Harness 敏感性（全量 130 题，Table 7）：GPT-6 Astra 在 Codex CLI 71.93 vs Claude Code 70.85；Claude Opus 5.5 在 Codex CLI 65.24 vs Claude Code 66.11，差值均约 1 分。
   - **对 wiki 的映射：** [CADFlow 实体页](../../wiki/entities/paper-cadflow.md)

4. **工作流续作与接口消融（§5.3.2, Table 2, Appendix C.6）：**
   - 20 题子集（12 机械、4 建筑、2 土木、2 厂房；10 英 / 10 中），仅评下游检查项（上游预置零计分）。
   - **GPT-6.1 Sol**：原生 MCP+Python 基线 **68.41** → 干净中间状态续作 **69.94（+1.53）** → 纯 CadQuery **51.80（−16.61）** → 纯 GUI 截图/键鼠 **42.98（−25.43）**。
   - **Qwen3.8-Max**：基线 **26.32** → 续作 **34.80（+8.48）** → 纯 CadQuery **17.76（−8.56）** → 纯 GUI **12.13（−14.19）**。
   - 证明长程状态漂移与接入方式（原生特征树 API vs 无历史脚本/GUI）会剧烈改变得分。
   - **对 wiki 的映射：** [CADFlow 实体页](../../wiki/entities/paper-cadflow.md) · [Text-to-CAD](../../wiki/concepts/text-to-cad.md)

## 开源与复现说明

- **已开源**：评测代码 [wangyuchi369/CADFlow_Bench](https://github.com/wangyuchi369/CADFlow_Bench)（MIT）、基准数据 [YuchiWang/CADFlow_Bench](https://huggingface.co/datasets/YuchiWang/CADFlow_Bench)（CC BY 4.0）均已公开；需配合 Docker（FreeCAD / KiCad）与 Harbor 0.23.0 运行。
- 关联二手来源：[泊松比《2026 全球 AI-CAD 年终盘点！》](../blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md)。

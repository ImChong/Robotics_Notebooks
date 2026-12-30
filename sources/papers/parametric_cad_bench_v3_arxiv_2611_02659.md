# Parametric CAD Bench v3: Evaluating Agentic Parametric CAD Authoring from Text and Engineering Drawings

- **类型：** paper
- **标题：** Parametric CAD Bench v3: Evaluating Agentic Parametric CAD Authoring from Text and Engineering Drawings
- **作者：** Mei Chen, Yu Xia, Haipeng Mao
- **机构：** gNucleus AI, Inc.
- **arXiv：** <https://arxiv.org/abs/2611.02659>（v1，2026-11-02，cs.AI；榜单快照 2026-09-24）
- **HTML 全文：** <https://arxiv.org/html/2611.02659>
- **项目页：** <https://cadbench.ai/>（[站点归档](../sites/cadbench-ai.md)）
- **任务集与榜单：** <https://hub.harborframework.com/datasets/gnucleus-ai/cad-bench/v3>（冻结摘要 `sha256:8a786725d3648a76282fc5868df06da3d5e00d603f283573a53430803465d78a`）
- **代码（验证器）：** <https://github.com/gNucleus-AI/freecad-validator>（Apache-2.0，[仓库归档](../repos/freecad-validator.md)）
- **入库日期：** 2026-12-31
- **核对范围：** 已通读 arXiv:2611.02659v1 完整 HTML 全文（31 页对应正文、§1–§7、Table 1–8、Appendix A–E 含 Table 9–11）；同步核对 `gNucleus-AI/freecad-validator`（commit `e4c4212`，最新 tag `v0.11.0`；论文固定 `v0.6.0` / `2a5d67f`）的 `README.md`、`validator.py`、`cli/main.py`、`scorers/geometry_v2.py` 与 `scorers/spec_consistency_v2.py`。
- **通读：** 已完成
- **一句话说明：** 面向原生参数化 FreeCAD 文档的 100 题三工作流基准（文生建模 30 + 建后再改 30 + 工程图重建 40），用确定性几何相似度与规范一致性调和平均评测完整 model-agent 系统。

## 核心论文摘录

1. **三类工作流与版本演进（§1, §3, Table 1, Table 3）：**
   - 演进：v1（2026-05，100 题文生建模）→ v2（2026-09-08，强化校验与隔离）→ v3（2026-09-21 扩展编辑与图纸，09-24 纳入 Claude Opus 5.5）。
   - 100 题构成：**Text-to-CAD Creation（30）**、**Text-to-CAD Create-and-Edit（30）**、**Image-to-CAD（40，仅给工程图）**。
   - **关键限制（§3.1）：** Create-and-Edit 是**从文本两阶段自建**并分别保存 `answer_base.FCStd` 与 `answer_edit.FCStd`，**不提供外部初始 `.FCStd`**；对两份产物打分**无法证明**智能体实际复用了基体特征历史。
   - 100 个最终参考模型共含 687 个实体建模特征（均值 6.87，中位 6，范围 1–20）；Create-and-Edit 基体/目标均值 2.47 / 5.60；Image-to-CAD 均值 9.08。
   - **对 wiki 的映射：** [Parametric CAD Bench v3 实体页](../../wiki/entities/paper-parametric-cad-bench-v3.md) · [Text-to-CAD](../../wiki/concepts/text-to-cad.md)

2. **固定环境与确定性双轴评分（§4, Appendix A）：**
   - 环境：FreeCAD 1.1.0、Harbor 0.23.0、task schema 1.3、`gnucleus-freecad-validator` 0.6.0（v2 scorer）。
   - **几何相似度 $g$**：`surface_types`（0.05）、`volume`（0.175）、`surface_area`（0.175）、`principal_moments`（0.10）归一化后得 $p$，乘空间因子 $(0.50 + 0.50 q_{\mathrm{ICP}})$；OCCT 有向包围盒（OBB）最大相对误差 $\ge 10\%$ 或面数 $> 5000$ 或面/顶点数差异 $> 50\%$ 直接置零。
   - **规范一致性 $s$**：失效预算默认 10，$s = \max(0, 1 - f / \min(n, 10))$，默认相对容差 1%；依赖每题 `param_check.py` 与可选几何绑定。
   - **组合奖励**：调和平均 $H(g, s) = 2gs/(g+s)$（任一为零则零）；Create-and-Edit 嵌套为 $H(H_{\mathrm{base}}, H_{\mathrm{target}})$；总分按 30/30/40 加权。
   - **对 wiki 的映射：** [Parametric CAD Bench v3 实体页](../../wiki/entities/paper-parametric-cad-bench-v3.md)

3. **2026-09-24 榜单快照与配对分析（§5.1–5.4, Table 4–5）：**
   - 13 个 model-agent 系统：整体点估计最高为 **Claude Code + Claude Opus 5.5（61.03%）**（Creation 50.87%、Create-and-Edit 39.69%、Image-to-CAD **84.66%**），其次 **mini-swe-agent + Opus 5.5（57.96%）**、**Codex + GPT-6 Astra（56.87%，Create-and-Edit 最高 44.37%）**、**Claude Code + Claude Fable 5.1（56.75%，Creation 最高 55.48%）**。
   - **Opus 5 → 5.5（Claude Code，Table 4）：** 总分 50.86% → 61.03%（+10.18 pp，配对 95% CI 5.22–15.13 pp）；Image-to-CAD 62.64% → 84.66%（**+22.02 pp**，22 胜 / 15 近似 / 3 负，中位增幅 7.62 pp），按 30/30/40 权重贡献了**约 87%** 的总分增量；Creation 仅 +1.39 pp，Create-and-Edit 仅 +3.17 pp。
   - **多模态分差最大**：13 个系统在 Image-to-CAD 上跨度达 **76.49 pp**（8.18%–84.66%），远大于 Creation（32.16 pp）与 Create-and-Edit（21.14 pp）。
   - **效率与成本（§5.4）：** **Codex + GPT-6 Astra** 单分 API 成本最低（**$5.59/分** = $317.81 / 56.87）且单题平均耗时最短（**14.42 min**）；Opus 5.5（Claude Code）高 4.17 分，但 API 成本 1.81×、耗时 2.25×（32.51 min）。
   - **对 wiki 的映射：** [Parametric CAD Bench v3 实体页](../../wiki/entities/paper-parametric-cad-bench-v3.md) · [PDF 图纸 PMI 提取对比](../../wiki/comparisons/pdf-engineering-drawing-pmi-ocr-vlm.md)

4. **失败分布与局限（§5.5, §6, Table 6–8）：**
   - 1,300 次最终试验中 **393 次（30.23%）得零分**（Creation 22.56%、Create-and-Edit **41.54%**、Image-to-CAD 27.50%）；326 次涉及几何零分，33 次仅规范一致性零分，其余为异常/缺失/崩溃。5 题全部 13 系统零分（全在 Create-and-Edit），15 题至少一系统满分 1.0。
   - 典型局限：仅限单实体 `PartDesign::Body`，不覆盖装配配合、FEM/FEA、可制造性签核与自由曲面；不同特征树产生不同面分解也会压低面心 ICP 分数；单次采样且存在系统级混淆因素（不能等同纯粹模型能力）。
   - **对 wiki 的映射：** [Parametric CAD Bench v3 实体页](../../wiki/entities/paper-parametric-cad-bench-v3.md)

## 开源与复现说明

- **已开源**：评分验证器 [gNucleus-AI/freecad-validator](https://github.com/gNucleus-AI/freecad-validator)（Apache-2.0）、Harbor 任务集与公开运行轨迹 [gnucleus-ai/cad-bench v3](https://hub.harborframework.com/datasets/gnucleus-ai/cad-bench/v3)（Apache-2.0，镜像内 FreeCAD/OCCT 为 LGPL-2.1）。
- 关联二手来源：[泊松比《2026 全球 AI-CAD 年终盘点！》](../blogs/wechat_poisson_ratio_ai_cad_2026_roundup_2026-12-30.md)。

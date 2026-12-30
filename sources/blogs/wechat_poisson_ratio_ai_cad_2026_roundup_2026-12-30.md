# 2026 全球 AI-CAD 年终盘点！（公众号二手综述归档）

> 来源归档（blog / 微信公众号）；仅摘录关键线索并对重要引用溯源，不转载原文全文或图片。

- **中文标题：** 2026全球AI-CAD年终盘点！
- **英文标题（编者译）：** 2026 Global AI-CAD Year-End Review
- **公众号 / 作者：** 泊松比（公众号简介：CAE/CFD 仿真及工业 AI 智能体开发）
- **发表日期：** 2026-12-30 09:09（页面显示 `Dec 30, 2026, 9:09 AM`）
- **原文链接：** <https://mp.weixin.qq.com/s/Ikrcams7HQaqKOHD_6vLFQ>
- **类型：** blog / year-end digest
- **入库日期：** 2026-12-31
- **核对范围：** 通过 Orca 内置浏览器完整读取公众号正文 4,954 字符（导语、四组关键数字卡片及 01–06 六个章节、文末推荐阅读外链）；正文重绘示意图（图 01–06）未做像素级核查。同时**额外通读并核验**文中引用的两篇核心一手论文：[CADFlow（arXiv:2612.41332v1）](../papers/cadflow_arxiv_2612_41332.md) 与 [Parametric CAD Bench v3（arXiv:2611.02659v1）](../papers/parametric_cad_bench_v3_arxiv_2611_02659.md)，并通过检索核对 AdamBench、OpenAI × Mazda、Autodesk AutoTimeline、Recursive × 空研工業、SketchPro、CloudNC、Siemens/GEHA 等公开资料线索。**本页对应二手公众号盘点，且正文附图未逐张复核、部分厂商案例未获原始测试报告，因此标记为 `未完成`；不作为 wiki 实体页的 `original:` 一手通读依据。**
- **通读：** 未完成
- **核心判断：** 2026 年 AI-CAD 已能把任务推进到「第一版几何/脚本可用」附近，但真正决定工程价值与可投产性的瓶颈在于**特征树与设计意图保留、原生接口（MCP/Python vs GUI）、仿真/加工约束验证、人工复核成本与责任签字**。

## 六章节提要

1. **一张「像那么回事」的工程图**：以 GPT-6.3 Astra 支架出图与 CADCAM Tracker 软钳口夹具仿真实验为例，指出符号齐全不等于理解设计基准，脚本跑通不等于可加工落座。
2. **CAD 厂商争的不只是聊天入口**：对比 Autodesk Fusion AutoTimeline（STEP 逆向特征时间线）、达索 CATIA LEO（法拉利前机盖局部改型）、大众车门模块化重建 PoC 与马自达 × OpenAI 碰撞吸能盒闭环。
3. **模型更便宜了，项目就一定会省钱吗**：引用 Adam Research（AdamBench）成本/得分对照、TechDraw AI 的 M8 螺旋牙螺杆小样本实验与 Parametric CAD Bench v3 的增量拆分，强调区分推理成本、代码无报错率与特征树继承。
4. **同一个模型，换一种接法就是另一回事**：引用 CADFlow 20 项子试验，对比原生 FreeCAD MCP/Python 与纯 GUI 截图操作，建议采购时分开验收模型能力与原生接口。
5. **先落地的地方往往没有演示视频那么玄**：汇总空研工業找图试点、设序科技 × 东中自动化自动出图、CloudNC Quote Agent、GEHA 图纸检查与 SketchPro 审图流程对照，并提示区分**精确率（precision）**与**召回率（recall）**。
6. **真正的验收，从一张已经发生的变更单开始**：建议用历史工程变更单（ECN/ECO）测试重开文件、约束联动、剖视图/尺寸/BOM 一致性与机构行程，而非只看首版生成视频。

## 引用资料一手溯源与核对表

| 编号 | 公众号提及案例 / 基准 | 溯源状态 | 一手链接与核实口径 |
|---|---|---|---|
| 1 | **CADFlow**（130 任务、GPT-6 Astra 71.93、GPT-6.1 Sol 68.41 vs GUI 42.98） | **已通读全文 + 源码核对** | [arXiv:2612.41332v1](https://arxiv.org/abs/2612.41332) · [GitHub](https://github.com/wangyuchi369/CADFlow_Bench) · [归档](../papers/cadflow_arxiv_2612_41332.md)。**核实**：130 任务跨 5 领域（含土木 14 与电路/PCB 12）；12 模型中 8 个总分 < 50；20 项子集（12 机械/4 建筑/2 土木/2 厂房）GPT-6.1 Sol 基线 68.41、CadQuery 51.80、GUI 42.98、续作 69.94。 |
| 2 | **Parametric CAD Bench v3**（总分增量约 87% 来自看图重建；未验证特征树继承） | **已通读全文 + 源码核对** | [arXiv:2611.02659v1](https://arxiv.org/abs/2611.02659) · [cadbench.ai](https://cadbench.ai/) · [freecad-validator](https://github.com/gNucleus-AI/freecad-validator) · [归档](../papers/parametric_cad_bench_v3_arxiv_2611_02659.md)。**核实**：Claude Code 下 Opus 5 → 5.5 总分 50.86% → 61.03%（+10.18 pp），Image-to-CAD 62.64% → 84.66%（+22.02 pp），按 30/30/40 权重约占总增量的 **87%**；论文 §3.1 明确说明 create-and-edit 仅评分双文件，**不证明**复用特征历史。 |
| 3 | **Adam Research / AdamBench**（High 档 −61% 成本、均分 −0.2；Max 档 +2.3 分） | **公开摘要核实（官网 403）** | `https://adam.new/blog/gpt-6-3-astra-on-adambench`（直抓返回 403，经检索摘要核对）。2026-12-15 评测：GPT-6.3 Astra vs 6.2 Astra，High 档 87.9 vs 88.1（−0.2）、推理成本降 61%；Medium 档降 66%；Max 档 91.5 vs 89.2（+2.3）。公众号给出的 $7.95 → $3.10 与 Max +15% 成本**未获直连原页逐字复核**，保留为二手引述。 |
| 4 | **OpenAI × Mazda 碰撞吸能盒**（NX + HyperMesh，吸收能量近两倍） | **检索摘要核实** | 2026-12-09 公开案例（未在本次取得 openai.com 直连原文）。摘要证实：Codex skills 封装设计/仿真规则，调用 Siemens NX、HyperMesh 及求解器迭代前防撞吸能盒（矩形坯件起步），仿真中重量更轻、吸能近 2× 且峰值力相当；无实车碰撞或风洞验证。 |
| 5 | **Autodesk Fusion AutoTimeline**（STEP 转参数化特征时间线） | **检索摘要核实** | Autodesk University / Fusion Design Extension 技术预览，针对无历史实体（STEP/IGES）预测并校验候选特征序列（拉伸、倒圆角、放样、扫掠、抽壳、阵列、镜像等）。 |
| 6 | **Recursive × 空研工業**（找图平均 4.5 分钟；审图精确率约 90%） | **检索摘要核实** | Recursive（`recursiveai.co.jp`）2026-11 新闻披露：福冈工厂试点，70 年冷却塔图纸库，平均找图耗时约 4.5 分钟，估算年省约 90% 找图工时。公众号提到的「审图原型约 90% 精确率（属实率）」需与召回率区分，**未直连原始新闻核实具体测试集**。 |
| 7 | **SketchPro**（Opus 5.5→5.6：19%→36% vs 67%→85%） | **检索摘要核实** | `sketchpro.ai` 建筑施工图红线审校厂商测试；检索证实 Opus 5.6 在 SketchPro 流程下找出 85% 已知问题，独立基线 19%→36%。**样本量与误报率未公开**，属厂商自测。 |
| 8 | **CloudNC Quote Agent** | **检索摘要核实** | `cloudnc.com` 公开产品：解析 RFQ、2D 图纸与 3D CAD 模型，输出加工风险、工艺路线与工时报价草稿。 |
| 9 | **Siemens Solid Edge / Designcenter × GEHA** | **检索摘要核实** | `siemens.com` 案例：GEHA 用于图纸/BOM 校核（例如发现缺失的 150 mm 运输轮规格）。 |
| 10 | **CADCAM Tracker 软钳口实验**（11.06 mm³ 干涉、3 mm 小刀偏 0.55 mm） | **线索核实（视频未读）** | YouTube CADCAM Tracker 演示 GPT-6.3 Astra 软钳口设计并在 FreeCAD 检查刀路；公众号具体数值（11.06 mm³、0.55 mm）未观看原视频复核。 |
| 11 | **TechDraw AI（M8 螺杆实验）** | **未核实原始实验页** | `techdrawai.com` 存在，但「两代 Astra 各跑两次、3 次导出 STEP 超时」细节未获直连原页复核。 |
| 12 | **Dassault CATIA LEO（法拉利前机盖 88 s）** | **部分核实（88 s 未复核）** | 3DEXPERIENCE 平台 AI 虚拟助手 LEO 为真实公开产品；法拉利前机盖「88 秒改两处 5 mm 圆角与铝材」具体手册细节未获一手页面复核。 |
| 13 | **大众车门模块化 PoC（50h/80h、60+ 仿真配置）** | **未核实一手报告** | 公众号提及但未附来源链接，保留为待查线索。 |
| 14 | **设序科技 × 大连东中自动化（6–8× / 3–5×）** | **供应商披露（未核实）** | 公开检索未命中对应东中自动化案例原文；公众号已标注「供应商披露」，按待核实商业宣传口径对待。 |

## 对 wiki 的映射

- [CADFlow 一手论文实体页](../../wiki/entities/paper-cadflow.md)
- [Parametric CAD Bench v3 一手论文实体页](../../wiki/entities/paper-parametric-cad-bench-v3.md)
- [文字生成 CAD（Text-to-CAD）](../../wiki/concepts/text-to-cad.md)
- [PDF 图纸 PMI 提取：OCR 与 VLM 可靠性比较](../../wiki/comparisons/pdf-engineering-drawing-pmi-ocr-vlm.md)

## 补充说明

- 公众号原文结尾附带的「散热资料」历史文章推荐列表（2020–2022）与本文 AI-CAD 盘点无关，不收录。
- 文中「四组关键数字」来自不同任务、样本与统计口径，**不能相加或互作倍数比较**。

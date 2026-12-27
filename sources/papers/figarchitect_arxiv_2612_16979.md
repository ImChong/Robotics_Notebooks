# FigArchitect: Multimodal Agent Policies for Native Editable Scientific Figure Generation

- **作者：** Siyu Yan、Yifan Chang（共同一作）、Jie Zhang、Shuaiqi Cheng、Jieying Li、Kang He、Kaipeng Zhang、Bo Zhang、Song Guo、Yihao Liu（后二者通讯作者）
- **机构：** 上海人工智能实验室、香港科技大学、上海创智学院、中国科学技术大学、香港科技大学广州校区、武汉大学
- **日期：** 2026-12-10，arXiv v1，预印本
- **原文：** https://arxiv.org/abs/2612.16979v1 · [PDF](https://arxiv.org/pdf/2612.16979v1)
- **项目页：** https://sgysy.github.io/figarchitect/
- **代码：** https://github.com/SGYSY/FigArchitect
- **归档：** [项目页](../sites/figarchitect.md) · [代码](../repos/sgysy-figarchitect.md)
- **入库日期：** 2026-12-28
- **核对范围：** v1 PDF 36 页，正文 §1–6、图表及补充 S1–S6（工具契约、约束评分、完整评测分项、成本/不确定性、人工偏好、修复案例、生成与评审提示）。依据 PDF 文本、图题、表格阅读；图集中具体小字未逐一辨认，不声称逐图复核科学内容。
- **通读：** 已完成

## 方法（§3，S1、S6）

- 固定参数多模态策略按当前状态做逐步工具选择，状态由契约 A、可定位场景对象 Z、资产绑定 L、候选证据 E 组成。先保存 contract，区域 2–7 个、每区域 1–6 个复合组件是 S6 提示约束；关系端点、阅读顺序、表示类型与对象信息一并保存。
- 原生文字、形状、路径、连接线与图表保留可编辑结构。Python chart 工具输出原生轴、标注和数据记号，不调用图像模型；局部难以用原生几何表达的视觉符号可用独立图像层，最多两个不同图标，image2_icon 名称实际对应 Qwen-Image-2.1。非整图生成再矢量化。
- 每次成功提交递增 revision，已有 render/diagnostics 失效；确定性检查对象 ID、组件归属、连接、几何、图表与资产绑定。相同底模的独立 critic 看原文、渲染及错误，区分 scene 层错误与 contract 层错误，提出最小修复范围。最多三轮 critic、两次成功模型修订；第二次须首修提升≥3分、契约缺陷或硬错误仍存在；90分且无硬错误/契约缺陷可提前停止。24轮可扩32，48调用为成本提示；最高分可导出候选及其完整状态被恢复，同分取较晚版本。
- 对 wiki 的映射： [FigArchitect](../../wiki/entities/paper-figarchitect.md)。

## 结果（§4–5，S2–S4）

| 方法 | CraftBench Overall | FigureBench Overall |
|---|---:|---:|
| Qwen Direct SVG | 6.415 | 7.419 |
| GPT-6 Astra Direct | 6.810 | 8.007 |
| Codex–Astra | 6.758 | 7.960 |
| AutoFigure-Edit | 5.042 | 5.328 |
| Crafter | 6.436 | 7.084 |
| FigTree 一轮 | 5.570 | 5.811 |
| FigArchitect–Qwen | 7.168 | 8.468 |

CraftBench 59 项，FigureBench 300 项（Crafter/FigTree 后者仅共享100项，不可直接按全300样本比较）。CraftBench=(3F+1.5R+A)/5.5，FigureBench 八维等权。外部 Gemini 3.8 Flash temperature 0，有效评分均值，不是科学准确率或图编辑性自动证明。
共享20+100任务中，Qwen full 7.314/8.550 vs direct 6.582/7.526；DeepSeek 7.091/8.466 vs direct 6.818/8.078。无层级 7.100/8.181，native-only 6.895/8.437，无详细 critic 7.041/8.443。相同 Qwen 的 AutoFigure-Edit 5.464/7.727（栅格草图使用 Qwen-Image-2.1）。
成本（补充 Table S6）：全评测可用记录均值 $0.1215 vs Codex $1.8522/交付图，外部评审不计；直接 Qwen $0.0060，非所有方案都省钱。共享120任务 Qwen 105、DeepSeek 115 条完整用量记录；329任务共同完整交付记录 $0.1215/$1.8544，223任务计入所有已记录尝试为 $0.2126/$1.9551。Qwen平均16.26调用、573.17k输入（357.97k缓存）与177.62k输出，非低延迟单次推理。
出版形式/可读性的≥2级缺陷：Codex 67/8、并集70；本法19/2、并集20（120共享任务）。固定1063×1004适配预览，非实际印刷阅读实验。三个博士评审每人120任务对六方法匿名排序：均名次1.875（95%任务bootstrap 1.767–1.989），Top1 172/360、Top2 277/360；对Codex 270/360判断偏好、98/120任务多数偏好；Kendall W .595，非完全一致。FigTree 先导12尝试花$68.15（含重试），仅8配对多轮6.448 vs单轮6.408，模型与预算有差异。
- 对 wiki 的映射：[FigArchitect](../../wiki/entities/paper-figarchitect.md)。

## 适用边界与案例（§6，S5）

- DiffSF 局部修复案例内部评分84→91；非独立基准评分。两张残余严重度2图仍需放大数学标注/矩阵。
- 重构关系、连接、公式需要研究人员逐项审核；数字 token 检查无法确认数字与变量/单位配对正确。图标内像素非可逐笔编辑；复杂写实图/自由绘画不在主应用范围。
- 多次API调用增加时延和token；模型评分和三位评审的结果不保证所有论文、读者或供应商价格。
- 对 wiki 的映射：[FigArchitect](../../wiki/entities/paper-figarchitect.md)。

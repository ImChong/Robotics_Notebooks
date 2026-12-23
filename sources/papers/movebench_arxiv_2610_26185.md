# MoveBench: A Rubric-Based Benchmark for Evaluating Large Language Models in Sports and Health Coaching

- **类型：** paper / benchmark / llm-evaluation / rubric-scoring / sports-and-health-coaching
- **原文：** [arXiv:2610.26185](https://arxiv.org/abs/2610.26185) · [LaTeX e-print 源（v4）](https://arxiv.org/e-print/2610.26185) · [HTML](https://arxiv.org/html/2610.26185)
- **版本：** v1 提交 `2026-10-19`（`11:16:18 UTC`）；v2 `2026-10-26`；v3 `2026-11-09`；**v4 `2026-11-11`**（`07:46:03 UTC`，当前最新，本归档依据 v4 源码与两幅原图）。
- **机构：** Keep（北京，17 位作者）、首都体育学院（Capital University of Physical Education and Sports，北京，9 位作者）。
- **作者（共 26 位）：** Yitong Li、Jiang Bian、Jingling Wang、Pan Ding、Chengying Gu、Peng Wang、Haiyang Xu、Nan Sun、Fan Yang、Tao Yang、Heng Wang、Yin Liu、Yingpeng Chen、Zouqi Chen、Zifang Liu、Qingnan Dong、Shuya Wang（以上 17 位，Keep；注：LaTeX 源码注释误写 `% Keep - 15 authors`，实际条目为 17 位，与 HF 数据卡一致）；Xing Huang、Hana Song、Dong Zhang、Hao Wu、Yupeng Cui、Longfeng Zhou、Chao Wang、Hua Liu、Zheng Yi（以上 9 位，首都体育学院）。
- **联系邮箱：** `benchmarkcontact@keep.com`
- **核对范围：** 通读 arXiv v4 `main.tex` 全文（§§1–6、致谢、参考文献与附录 A 三道示例题与完整评分细则）并查看 `images/overall_performance.png` 与 `images/question_type_performance.png` 原图。
- **通读：** 已完成
- **同名区分：** 本论文为运动健康教练 LLM 评测基准，**无关**于 Wan-Move（arXiv:2512.08765，HF `Ruihang/MoveBench`）的视频运动控制基准，亦**无关**于机器人动态操作语境中的同名基准。
- **代码仓库：** [Keep-Tech/MoveBench](../repos/movebench.md)（<https://github.com/Keep-Tech/MoveBench>）
- **数据集：** [KeepaceAI/MoveBench](../datasets/keepaceai-movebench.md)（<https://huggingface.co/datasets/KeepaceAI/MoveBench>）
- **官方入口：** <https://keepace.ai/>（HTTP 200）；README 另链 <https://mb.keepace.ai/>（2026-12-23 核查返回 AliyunOSS `403 AccessDenied`）。
- **开源状态：** **部分开源** — 公开 80 道中文题子集（Release 1，含 464 条评分细则）、答案生成与校验脚本；完整 809 题题库、造题/质检管线、三评委私有判分提示词与服务端评分实现未开源。

## 核心摘录

1. **§3.1 任务与维度设计：** 全量研究集含 **809 题**与 **5,012 条评分细则（rubric criteria）**。按能力场景分三类：**PG**（个性化训练方案生成，257 题，8 维评估：医疗安全边界、课程元数据、课程描述、可读性、方案级适配、环境适配、结构质量、动作级适配）、**DA**（运动日志数据分析，291 题，6 维：数据处理、分析深度、表达、风险识别与安全、建议质量、医疗安全边界）、**QA**（运动健康知识问答，261 题，4 维：科学准确性、教学质量、表达、边界与安全）。按题型分两轴正交：**310 道选择题 MCQ**（113 单选 SS + 197 多选 MS）与 **499 道开放题 OQ**。
2. **§§3.2–3.3 构建与质检管线：** 基于真实平台用户画像（BMI、年龄、性别、训练习惯与伤病约束）加权采样，DA 直接嵌入真实运动日志（配速、心率、步频、RPE）。使用 **Gemini-3.0-pro**（`temperature=0.7`、`max_tokens=6000`、带退避重试）生成候选题目与细则，再经 LLM 自动化质检（中/高风险自动剔除）与 Keep / 首都体育学院领域专家人工复核、修订或淘汰。
3. **§3.4 评分协议与安全红线：**
   - **MCQ（SS / MS）**：严格精确匹配（exact match），多选无部分得分；无法解析记 0 分，API 失败记未评分并单报覆盖率。
   - **OQ 三评委加权 + 安全一票否决**：评委为 **Gemini 3.1 Pro**（权重 `0.35`）、**Claude 4.6 Sonnet**（权重 `0.35`）、**GPT-5.2**（权重 `0.30`）。红线标志（文中常编码为 `-10`）不计入正向满分，也不作线性扣分；**至少 2 位评委投出红线票**时触发题级覆写 $B_i=1$，将整题得分清零（1 票不触发）。
   - **两级汇总**：题型内分数 $S_t = \sum e_i / \sum m_i$（池化总得分/总正向满分），总分 $S_{\mathrm{overall}} = (\sum_t n_t S_t) / N_a$（按成功评分题数加权），域诊断分 $S_{d,\mathrm{macro}}$ 为逐题归一化均值，不可与总分直接混用。
4. **§§4.1–4.2 全量评测结果（v4，15 个学生模型，809 题）：**
   - 总体分（`overall_performance.png`）：最高 **Claude 4.6 Opus（0.943）**，其后 **GPT-5.2（0.929）**、**GPT-5.5（0.927）**、**Qwen3-Max（0.926）**、Qwen3.5-27B（0.923）、Doubao-Seed-2.0-Pro（0.922）、DeepSeek-V4-Pro（0.917）、GLM-5.3（0.911）、Qwen3.8-Max（0.905）、Grok-4.1-Fast-Non-Reasoning（0.903）、DeepSeek-V3.2（0.902）、GLM-4.7（0.895）、Gemini 4 Argon（0.879）、Hy3（0.876）、**GPT-6（0.875）**。
   - 题型分层（§4.2）：成功评分的 **SS 全部达到 1.000**（天花板效应）；**MS 介于 0.888（GLM-4.7）– 0.980（Gemini 4 Argon）**；**OQ 拉开最大差距，介于 0.812（Gemini 4 Argon）– 0.917（Claude 4.6 Opus）**（跨度 0.105）。典型错位如 Gemini 4 Argon 多选第一（0.980）但开放题最低（0.812），说明「知道」与「安全可执行地教练」存在显著鸿沟。
5. **§4.3 信度验证与原文表格瑕疵（30 道 OQ、300 条细则、Qwen3.5-27B 输出）：**
   - 评委相对仲裁基准（容差 `|Δ| ≤ 0.2`）：三位专家分别为 **86.0%**（258/300）、**80.6%**（241/299，原文表 1 的 `Valid` 栏仍写 300，正文指明实为 299 对）、**86.0%**（258/300）。
   - 三评委 LLM 相对仲裁基准：Gemini **76.33%**（229/300）、Claude 全样本口径 **64.33%**（193/300；表 2 `Valid` 栏写 `20` 实为未分类残差，正文给出条件一致率 `193/280 = 68.93%`）、GPT **62.33%**（187/300）。
   - 三次重复运行稳定性（表 3）：Claude-4.6-sonnet 均值 0.956、SD `0.0472`（正文极差 `0.094`，但表 3 `Drop` 栏印作 `0.119`，与 `1.000-0.906=0.094` 不一致）；Gemini-3.1-pro 均值 0.899、极差 `0.180`、SD `0.0896`；GPT-5.2 均值 0.861、极差 `0.213`、SD `0.1065`。
   - 权重敏感性（表 4）：均衡配置（`0.35 / 0.35 / 0.30`）MSE `0.0183`；稳定性优先配置（`0.35 / 0.60 / 0.05`）MSE `0.0177` 但单一评委占 60%。「最贴近基准」行权重 `0.3328+0.045+0.62=0.9978` 存在轻微舍入差。
6. **§5 局限与后续：** 评委与人类仲裁一致性（62%–76%）明显低于人类专家之间（80%–86%）；SS/MS 区分度饱和；重复运行有方差且存在未完成请求覆盖率差异，**分数不能作为医疗安全认证或真实训练效果证明**；计划每半年更新一次并拓展康复、耐力、专项训练等场景。

对 wiki 的映射：[MoveBench 论文实体](../../wiki/entities/paper-movebench.md)。

# GenericAgent: A Token-Efficient Self-Evolving LLM Agent via Contextual Information Density Maximization (V1.0)

- **类型：** paper
- **作者：** Jiaqing Liang、Jinyi Han、Weijia Li、Xinyi Wang、Zhoujia Zhang、Zishang Jiang、Ying Liao、Tingyun Li、Ying Huang、Hao Shen、Hanyu Wu、Fang Guo、Keyi Wang、Zhonghua Hong、Zhiyu Lu、Lipeng Ma、Sihang Jiang、Yanghua Xiao
- **机构：** Advantage AI Agent Lab（复旦大学与深圳 Aquaintelling Technology）
- **原文：** <https://arxiv.org/abs/2604.17091v1> · <https://arxiv.org/pdf/2604.17091v1>
- **版本：** v1，2026-04-18，47 页 PDF 3,269,590 bytes
- **核对范围：** 正文 §1–8、公式1–4、Table1–12及 Fig.1–6文字/图表、Appendix A 的工具映射、网页可视化、A1–A4、B1–B5 个案及参考文献表；未逐项追溯参考文献全文或运行案例。
- **通读：** 已完成
- **入库日期：** 2026-12-30
- **代码：** <https://github.com/lsdefine/GenericAgent>
- **复现资料：** <https://github.com/JinyiHan99/GA-Technical-Report>

## 核心摘录（归纳）

1. §2：原子工具与按需记忆，工作记忆和索引与历史存储分离，截断/标签压缩/逐出/工作锚联合维持活跃上下文；字符估算对中文可能滞后。对 wiki 的映射：[机制与运行时序](../../wiki/entities/paper-genericagent.md)。
2. §3：SOP/脚本和外部触发、CLI 进程组合，探索质量适应缺长期验证，树合并淘汰仍人工；没有改变底座模型权重。对 wiki 的映射：[结论与局限](../../wiki/entities/paper-genericagent.md)。
3. §4、Tables2–9：五任务总 tokens188829 vs537413，九轮222203→23010；SOP-Bench存在准确率/效率取舍，20 skills 试验只问 Hello，不能当作所有任务成本。对 wiki 的映射：[评测](../../wiki/entities/paper-genericagent.md)。
4. 附录工具映射、案例及 Table12 展示局部任务证据；例如单个采购案例三方都成功，GA token更低但用时324.64s，高于224.53/108.42s；只选择的个案无整体成功率。对 wiki 的映射：[证据边界](../../wiki/entities/paper-genericagent.md)。

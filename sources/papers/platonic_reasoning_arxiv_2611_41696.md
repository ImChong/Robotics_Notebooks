# Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data（arXiv:2611.41696）

- **论文：** <https://arxiv.org/abs/2611.41696>
- **全文 PDF：** <https://arxiv.org/pdf/2611.41696v1>
- **HTML：** <https://arxiv.org/html/2611.41696v1>
- **版本：** v1，2026-11-30，61 页；CC BY 4.0
- **作者：** Randall Balestriero、Yann LeCun
- **机构：** 布朗大学（Brown University）、纽约大学（New York University）、Advanced Machine Intelligence（AMI），论文首页标识
- **代码：** <https://github.com/galilai-group/platonic-reasoning>（MIT；固定提交 214d2d8e9025b4cea17d89783381f972a8bfdb9d）
- **模型与数据：** <https://huggingface.co/galilai-group>
- **官方演示：** <https://huggingface.co/spaces/galilai-group/platonic-reasoning>（核验时运行资源调度失败）
- **核对范围：** 通读 v1 PDF 61 页，§1–5、参考文献、附录 A–L、图 1–18、表 1–28；截断的附录 C/D/F 及表 18–20 后续调取确认。另读固定版本 README、USAGE、REPRODUCE、核心 reasoner.py 与 __init__.py，核对模型卡和发布状态。独立 anchors.py 访问超时，未声称逐文件通读整仓；reasoner 中 Walrus 回退路径已核实。未执行推理或复现 GPU 指标。
- **通读：** 已完成

## 原文脉络与条件

- §1–2、附录 A 定理 1–3：anchor 输出的可预测部分为条件期望 b(x)，形成跨模态对齐上限。A1 有限同分布、A2 对称视图核/边缘分布、A3 谱间隔、A4 人口谱目标精确最优、A5 总体中心化与白化。无法由另一模态推断的 anchor 噪声不会因 JEPA 凭空可恢复；线性映射与純旋转的适用范围不同。
- §3、附录 B–D：自动生成五类正视图、分离候选验证与后续映射配对。BERT-B 109M、10M Wikipedia 句子、每条 2 条想象文本，batch 2048、LR 2e-4、SIGReg 0.01，训练 300M 样本、30 epochs；Flickr30k 测试 1000 配对、旋转 1014 验证配对。
- §4、附录 E–G：统一 14 领域检索、描述与问答。The Well 21,000 条描述训练文本（1,266 独特模板，147 配置），300 独立验证对、2,000 测试、8,400 无标注池；盲问答子集 595 窗×5 问×3 抽样，8,925 次评分实例。两名 LLM 评分 0–10 后乘 10。表 7 gte-base 69.0、JEPA 66.2、微调 VLM 51.3。单系统随机描述上限 77.3，主要受系统识别影响；同系统预测子集需要单独验收。
- 附录 H 局限、I 相关工作、J 表 14–26 全结果、K 表 27 语料/anchor/切分及五类提示、L 表 28 逐域正视图实例。表 25 质谱十对映射 46.5、随机 53.6、仅问题 57.0，说明 anchor 信号不足时不宜强行推理。表 8 物理检索描述 194 ms GPU、13,288 ms 16 核 CPU、5.0GB；VLM 2,125–2,961 ms / 51–58GB，这不是包含 120B 问答的端到端时延。
- 论文有维度与视觉/语言对齐实证，不能推广为全部任务已超越 LLM/VLM，或直接证明机器人控制效果。

## 对 wiki 的映射

- [Platonic Reasoning 独立节点](../../wiki/entities/paper-platonic-reasoning.md)
- [固定源码与运行入口核对](../repos/platonic-reasoning.md)

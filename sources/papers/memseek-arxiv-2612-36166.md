# MemSeek: Learning Whole-Body Search and Spatial-Memory Recall for Humanoid VLAs

- **类型：** paper
- **作者：** Daesol Cho, Wontaek Kim, Donghoon Baek, Jeongeun Park, Jinwoong Park, Akash Iyer, Joobee Park, Andrew Lieu, Jeonghwan Kim, Vineet Kulkarni, Jude Rifai, MinKi Kim, JinSeong Park, Seong-yeol Yoo, Jeyoun Dong, Joonho Lee, Sehoon Ha
- **机构：** Georgia Tech, KAIST, Fulton Science Academy Private School, Keimyung University, ETRI, Neuromeka
- **原文：** <https://arxiv.org/abs/2612.36166v1>（2026-12-22）
- **项目 PDF：** <https://dscho1234.github.io/MemSeek/MemSeek.pdf>
- **数据：** <https://huggingface.co/datasets/sehoonha/memseek-dataset>
- **核验日期：** 2026-12-29
- **核对范围：** 获取 arXiv v1 6页和官方 6页 PDF、全文 §§I–IV、Fig. 1–5 图题与图表数值、Eq. 1–4、30 条参考文献；无独立附录。两个 PDF 字节哈希不同，但去除 arXiv 水印及空白后的全文文本一致；新增官网图表单独归档。
- **通读：** 已完成

## 核心证据

- 论文 §II-A：G1 29身体+12手+2颈+4骨盆四元数=47维绝对目标，H=50；腿/腰/骨盆交 SONIC，其他关节由关节控制器；无策略/伺服频率数值。
- §II-B：64 个地图对象 box，ORB-SLAM3 与 Boxer；36D几何、可视性、水平范围角及最后一帧 DINOv3/SigLIP。Qwen3.5 离线切子任务/命名目标，阶段标签 search/recall/act、9方向及4距离桶。
- §II-C–D：π0.5 视觉路径六历史间隔1s，VLM 最后指令 token 查询对象，argmax 含常数零 none；先训练视觉与分类损失 λ=0.001，冻住后训练记忆 top5 读本体和对象，无直接视觉和语言；先生成未来16×0.2s对象几何计划后生成身体与视线 flux，γ=1 iff 非空且不可见且水平距离>1m；每 chunk 一次；每步去噪速度混合，手臂/手由视觉专家负责。
- §III：P先见/N未见/H遮挡/M移动四条件；一项毛巾试验初步对照，20.6 vs34.2 s（−39.8%）；N 23.4 vs30.3；P无扫描66.7 vs25.0%；离线镜像79.5 vs1.6%；左右76.5/71.4 对16.7/87.5%；H39.0 vs108.8（−64.2%）。没有每组 N、完整任务成功率或全部基线实验；GR00T、OpenHLM 和 M 对照写为将来做。图1演示不替代统计。
- 论文仅提出一体化搜索和回返假设，不能以该初步结果断言全面胜过任何单路策略。官网扩大对照新增结果见 [独立项目页归档](../sites/memseek.md)。

## 对 wiki 的映射

- [MemSeek](../../wiki/entities/paper-memseek.md)

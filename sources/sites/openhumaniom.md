# OpenHumaniom: A Foundation Model for Humanoids and Beyond

- **URL：** <https://logosintelligence.ai/research/openhumaniom/>
- **类型：** Logos Intelligence Lab 2026 官方技术博客（不是已发布的独立论文）
- **作者：** Jiahui Zhang, Ze Huang, Bozhou Zhang, Zixuan Zeng, Chun Gu, Nan Song, Kaicheng Luo, Yuquan Zhou, Juntong Zhang, Jingyu Li, Xiaofei Wei, Siwei Huang, Yiming Chen, Yangang Zou, Zixiao Wang, Ruihan Wu, Zeyu Gao, Wei Xiao, Li Zhang。
- **代码：** <https://github.com/LogosIntelligenceLab/OpenHumaniom>；<https://github.com/LogosIntelligenceLab/Humaniom-Motion>
- **权重：** <https://huggingface.co/jasonzhango/OpenHumaniom-base>；<https://huggingface.co/DS-Zeng/Humaniom-motion>
- **数据清单：** <https://logosintelligence.ai/assets/pretraining/datasets.csv>；<https://logosintelligence.ai/assets/data-pipeline/humaniom-motion-datasets.csv>
- **数据示例：** <https://huggingface.co/datasets/zbzzbz/OpenHumaniom_Data>
- **核对范围：** 2026-12-31 下载公开网页，逐段核读中文全部正文（533 个提取行，约 28,483 字符）、架构标签、四阶段数据表、消融、运动重建各表、实机评测、RTC、SIMPLE/HumanoidArena/HUMANO 表、讨论、贡献者和 BibTeX；下载两份原始 CSV 并核计行数/时长。未逐段播放视频、操作渲染图或复核所有被引论文。正式论文与 Humaniom-Motion 论文均为待发。
- **通读：** 已完成

## 原始资料提炼

- 四阶段视频/人类动作/UMI/机器人交互分别 66,148 / 29,902 / 12,950 / 43,664 小时（显示合计 152,664）；CSV 独立计数 116 行（115 公开或派生、1 自采），used_hours 合计 152,677.029，差 13.029 小时，未公布去重/四舍五入具体处理，故不当作唯一视频小时。模型在统一物理槽位上屏蔽无有效标注的分量。
- Qwen3.5-0.8B 语义条件、LTX 视频流和操作/运动专家，流匹配 16 视频帧@10fps、48动作@30Hz 同为1.6s；OmniVGGT 空间监督权重0.1；动作、视频和任务 VQA 损失各1。
- Humaniom-Motion 估计摄像机佩戴者的全身、双手与相机运动，15 源清单 10,015.289h；博客称 H100 标注吞吐 >500fps，身体标注有效帧99.87%，手部原标注保留82.8%，非绝对准确率；代码 README 的旧版本性能口径另见仓库记录。
- 实机四种本体配置、19类任务、21.79h 示范为后训练，不等于预训练数据开放。G1 五项按3轮×10次测试联合微调平均83.33%；动态抓取94.67%，每轮25次共75次。评测条件和源码复核见实体页。
- 仿真 SIMPLE 六任务独立模型93.3%、16任务联合82.5%，HumanoidArena七任务82.38%，HUMANO100任务49.36% ID、37.34% OOD；不混合计分。真实控制与低层 WBC 对照 [Humaniom-WBC 博客](humaniom-wbc.md)。

对应：[OpenHumaniom](../../wiki/entities/openhumaniom.md)。

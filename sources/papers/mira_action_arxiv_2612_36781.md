# Mira-Action: Canonical Visual Action Maps for Robotic World Models

- **论文：** <https://arxiv.org/abs/2612.36781>
- **全文：** <https://arxiv.org/html/2612.36781v1>
- **PDF：** <https://arxiv.org/pdf/2612.36781v1>
- **版本：** v1，2026-12-22；arXiv perpetual non-exclusive license
- **作者：** Zeyuan He、Tianjia Liu、Yang-Tian Sun、Zehuan Huang、Rui Wang、Yan-Pei Cao、Li Jiang、Xiaojuan Qi
- **机构：** 香港大学、香港中文大学（深圳）、三启万物（VAST）、南方科技大学
- **项目页：** <https://vast-eden.ai/?p=mira-action>
- **代码：** <https://github.com/ZeyuanHe/Mira-action>
- **模型权重：** <https://huggingface.co/ZeyuanHE/Mira-Action>
- **核对范围：** 2026-12-24 通读 arXiv v1 HTML 全文 §1–5（含 §3.1–3.5、§4.1–4.9、公式1–9、图1–5说明、表1–7、参考文献；所见版本无独立附录）。项目页初始仅 Loading，继续核对站点 data/projects.js 中 Mira-Action 全条目与作者链接，已定位官方 GitHub 和 HF。代码核对及 CPU 入口结果见配套归档。
- **通读：** 已完成

## 原文脉络与条件

- §2–3：与 RGB 掩码 / 世界坐标 pointmap 区分。CCM 以固定参考姿态点坐标、掩码、投影视角表达可见面；同点颜色不依赖当前姿态。Wan2.2 共享冻结 VAE，分别 token 化 RGB 与 CCM，模态 embedding 及对应位置编码，条件不加噪；DiT 与模态 embedding 全量更新。
- §3.4：SigLIP + Action DiT；粗对应点重投影优化，细可微渲染匹配 CCM 与掩码。论文通用动作接口为每臂 7 维 EEF 偏量及夹爪；当前官方 RoboTwin 实现实际是绝对关节目标，另见源码归档。
- §4.1–4.4：Aloha-AgileX 八任务 800 随机场景。视频路线每任务 50 clean+500 random，1 epoch；逆动作恢复 5 epochs。VAE 重建 GT 表示与预测 CCM 分开评测：CCM solver 93.1% vs pointmap solver 90.8%，动作反演 88.5% vs 78.5%，GT 专家回放 93.0%。
- §4.5–4.7：闭环 50 clean/任务、5 epochs。OpenWAM Foundation 初始化 neural 48.1%、solver 35.5%；表5 五本体联训 solver 33.2% vs OpenWAM 2.0%，留出 ALOHA/Piper 三任务分别 29.7%/13.0%。G1-D 两任务各 10 回合，本身使用每任务 50 真机专家轨迹，不是零样本真机。
- §4.8–4.9：联合预测 RGB 与 CCM 相对仅 CCM 提高 5pp；细拟合强于纯粗初始化。表7 DROID 35,758、AgiBot World Beta 4,140、TableVerse Franka 23,804、ALOHA 15,698，共 79,400 回合、526.77 h、5,179,473 个九帧窗口。32 A800，FSDP hybrid sharding，全局 batch 1,344，一轮后 50 clean/task 微调五轮。solver 64.75%、neural 60.75%。
- 上述为作者报告。当前未独立运行 GPU、重现训练及真机实验。

## 对 wiki 的映射

- [Mira-Action 独立节点](../../wiki/entities/paper-mira-action.md)
- [项目页](../sites/mira-action-official.md)
- [源码与模型](../repos/mira-action.md)

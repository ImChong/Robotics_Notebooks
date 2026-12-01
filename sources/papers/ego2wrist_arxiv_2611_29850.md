# Ego2Wrist: Bootstrapping Wrist-View Synthesis from Egocentric Video

- **作者：** Ziyao Zeng、Xiatao Sun、Hao Wang、Ziyu Guo、Youheng Yao、Jingcheng Ni、Shenyuan Gao、Fengyu Yang、Renrui Zhang、Bangya Liu、Daniel Rakita
- **机构：** 耶鲁大学、Google DeepMind、布朗大学、英伟达、独立研究者、2077 AI
- **版本：** arXiv:2611.29850v1（2026-11-23）
- **原文：** [摘要](https://arxiv.org/abs/2611.29850v1) · [PDF](https://arxiv.org/pdf/2611.29850v1)
- **项目：** [官方项目页](https://adonis-galaxy.github.io/Ego2Wrist/)
- **代码 / 权重：** [官方仓库](https://github.com/Adonis-galaxy/Ego2Wrist) · [M0 LoRA 模型卡](https://huggingface.co/adonis126/Ego2Wrist)
- **核对范围：** arXiv v1 正文、表 1、图 1–5，附录的训练配方、数据划分、相机条件、HCC 失效、接触探针和三轮选样控制；另核对项目页、官方源码与模型卡。
- **通读：** 已完成

## 核读要点

- §3：同步头部与双腕视频分别经 VAE 编码，将潜变量沿宽度拼为面板。头部区保持已知，双腕区通过流匹配生成；测试输入不需要真实腕视频或逐帧腕部轨迹。论文另研究镜头、视场角与安装位姿条件，主表使用不带该相机条件的模型。
- §4.1–4.3：EgoPro、EgoTouch、EgoViz、HumanTouch 提供约 940 小时配对数据。主表 375 段（每段 49 帧）上，Ego2Wrist 头视角引导权重 3 时 LPIPS 为 0.365，微调 WorldWander 为 0.510；5 人对 48 段的比较中 76% 回答偏好前者。训练预算不同，不能只归因于面板架构；作者曾用部分测试片段决策，在从未监测的 257 段上仍报告 0.351 对 0.504。
- §4.4–4.5：HCC 利用同侧手在头部图像附近的区域，通过 DINOv3 patch 最近邻双向匹配估计内容一致性。每个候选窗口生成一次；首轮从 38,657 段保留 11,597 段，与真配对数据混训。三轮相较 M0 的标准集 LPIPS 差值 −0.0068，扩展 EgoPro 600 段 −0.0035；首轮在扩展集差异不显著。
- §5 / 附录 D–F：HCC 易高估头图裁切、对旋转和镜像等几何错误不敏感，也不宜在同一输入的多条生成中硬选最高分。接触探针结果提醒生成视角会丢失部分接触信息；没有用生成视频训练机器人策略或报告真机成功率。

## 对 wiki 的映射

- [Ego2Wrist 实体](../../wiki/entities/paper-ego2wrist.md)
- [项目页核验](../sites/ego2wrist-project.md)
- [开源仓库与模型核验](../repos/ego2wrist.md)

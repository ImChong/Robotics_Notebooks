# ReTone: Adapting Joint Impedance Beneath Frozen Humanoid Motion Trackers

- **论文：** [arXiv:2612.38709v1](https://arxiv.org/abs/2612.38709v1) · [PDF](https://arxiv.org/pdf/2612.38709v1)。
- **作者与机构：** Junyu Shi、Yong Sun、Yuyang Xu、Zhiyuan Zhang、Qiang Nie；香港科技大学（广州）、纽约大学。
- **核对范围：** v1 39 页，正文 §I–IX、表 I–II、补充 S1–S6、表 S1–S17、图 S1–S19 的方法/定量与照片图注；官方 README、资产说明、部署入口、适配器、CPU core 测试及模型卡。未作全仿真或真机试验。
- **通读：** 已完成
- **项目：** [官方项目页](https://sorenshi.github.io/retone-project-page/)。
- **源码：** [固定提交 4ed7ae0](https://github.com/SorenShi/retone/tree/4ed7ae07c0a1fbe3d842f159288f3fee2abf225f)，MIT；训练与遥操作代码待公开。
- **权重：** [固定 HF revision 1c9b4ef](https://huggingface.co/SorenShi/ReTone/tree/1c9b4efd1031d00a54292463121ff0d4708e49ae)，非 gated，MIT 适配器及第三方独立条款。包含浏览器 SONIC/SuperMimic ONNX 以及 deploy/v1.0.0 打包资源；ScaleBFM/HoloMotion 从上游另取。未下载全权重。

## 核读要点

- Eq.1–5、补充 S1：目标阻抗先于硬件补偿，延迟不能凭因果命令精确消除；理论标量稳定上限需逐策略标定。关节饱和、刚性双足支撑可观测性及有限命令幅度限制。
- 表 S5：每关节 41、全局 15；63,491 参数，每关节 GRU 持久状态；S2 训练 7,680 DAgger episodes。两种时钟，策略 50 Hz，仿真 200/1000 Hz。
- Table I/II、S3–S4：15,238 配对场景/跟踪器，三种种子；平均 79.6% 对原 56.9%、调优固定 71.2%。复算 jerk 相对降幅 45.31%。测试集选择固定增益及作者重新实现 TAM/ResMimic 的 50 Hz 接口是比较条件。
- S6：G1 1kHz 状态 / 50Hz 控制命令；X2 31 总关节，29 适配；真实载重与延迟，弱化是电机命令和遥测模拟而非真实损坏。G1 40% ×2.27 =0.908 标称交付刚度。实物为代表性案例，不是重复试验总体成功率。
- 开源部署 README 区分论文自己训练的 SuperMimic* 与公开独立复现版本；新版 G1 后端仅经过仿真、wire protocol 假机演练，ScaleBFM 实机振荡修复也未复验真机。原仓无模型 CPU core 测试 19/19（首次抽取漏 experiments，补齐官方 JSON 后全部成功）；没有模型推理或机器人硬件运行。

[独立页面](../../wiki/entities/paper-retone.md)

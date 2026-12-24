# ConfluxNav: Unifying RL Specialists via On-Policy Distillation for Generalist Embodied Navigation

- **类型：** paper
- **作者：** Aocheng Luo、Shaoan Wang（共同一作，后者项目负责人）、Shihan Kong、Xiheng Yu、Yifei Wang、Xingyu Chen、Dongyue Li、Weixin Wang、Tingxiang Fan、Junzhi Yu（后二者通讯作者）。
- **机构：** 北京大学、Light Origins、Zhongguancun Academy（作者项目页）。
- **发表：** arXiv v1，2026-12-21，18 页、10 图、9 表。
- **原文：** [arXiv 摘要](https://arxiv.org/abs/2612.34907) · [HTML](https://arxiv.org/html/2612.34907v1) · [PDF](https://arxiv.org/pdf/2612.34907v1)
- **项目页：** [ConfluxNav](https://luoac.github.io/ConfluxNav-web/)
- **代码与权重：** 项目页明确声明本论文是 LightNav-0.5 的后训练技术报告，并链接 [LightNav-0.5](https://github.com/lightorigins/LightNav-0.5)；[模型](https://huggingface.co/LightOriginsHQ/LightNav-0.5)。
- **核对范围：** 通读 v1 HTML §§I–VI、方程 1–18、算法 1–2、图 1–10、表 I–IX、Implementation Details 附录 A–C 及参考文献；核对项目页完整文字、代码和公开模型清单。未逐帧观看演示或重跑训练/真机。
- **通读：** 已完成

## 论文要点

1. 共享 Qwen3.5 SFT 初始值后，独立强化指令跟随、目标导航、视觉追踪三类专家，避免共同奖励更新的任务干扰。SFT 混合 10.2M/4.8M/2.9M 三类导航样本与 5.2M VQA 样本。
2. 文本与单路 RGB 历史输入。当前图上两个离散点各用两个坐标 token（每轴 100 档，若目标不可见则用 novis）。三个 256 项 RVQ 层表示 10×3 的 SE(2) 相对增量，解码后为 0.1s 间隔的当前本体坐标航点；模型没有独立连续动作头。训练时可随机化相机位置和种类；实际发布实现的序列格式须以 checkpoint 配置为准。
3. 专家训练每次取 48 个实例、每实例 8 回合，丢弃全成功组并最多保留 32 组；VLN/ObjectNav 对全失败组保留分级奖励，标准差下限 0.1。一次 on-policy 梯度更新（无重要性比裁剪或参考 SFT KL），冻结视觉编码器，按事件保留每回合至多 32 个决策。
4. 多教师 OPD 由学生自己交互，数据源决定唯一教师。冻结教师对学生采样 token 给分，不混合各教师分布、不使用任务奖励。每 token 反向 KL 梯度采用 Huber 裁剪 log-ratio，c=3，128 实例/更新；4B、2B、0.8B 共享动作语言。
5. 全景 R2R/MP3D/DT 三项均值：4B SFT 63.3、独立专家组合 76.0、多任务 RL 74.2、MOPD 75.8；2B 60.4/72.9/74.0；0.8B 57.7/66.3/69.4（SFT/多任务RL/MOPD）。各规模仅一次训练，联合 RL baseline 未作专门联合调参。
6. 全景 4B 学生十项 SR 依次 79.5、85.3、65.8、80.1、83.8、63.0、65.3、58.0、91.2、82.1；表 V 顺序 R2R、RxR、MP3D、HM3D v1/v2、OVON seen/synonyms/unseen、STT/DT。论文 0.8B 结果不等于 Flash 端侧发布视频。
7. 仿真推理测试 RTX PRO 5000 Blackwell 单卡、10 R2R val-unseen 回合、batch 1；项目页 4B 全景平均 153ms，0.8B 71ms。Go2 真机采用 Jetson 相机和 RTX4090 服务器，80 帧平均从图像处理到收到计划 269.6ms（相机 15Hz，不是模型或控制器频率）。
8. Go2/G1 使用同一 4B 模型。指令跟随 5/5 与 4/5（G1 手臂转角碰墙）；寻找消防栓箱两者 5/5；30s 追踪实验五次均未丢目标，论文并未给每种本体分别的追踪分母。不能外推持续安全性。
9. 附录：SFT 16 H100/22h，AdamW lr1.5e-5；RL 每次用 8 RTX PRO 5000 Blackwell 与 32 Habitat 实例，lr1e-6；MOPD 同 lr 及 8 GPU 节点。实际公开仓库是推理/服务/评估，不代表训练程序或全部学生 checkpoint 已发布。

## 发布版核对

官方页面将 ConfluxNav 定义为 LightNav-0.5 后训练报告，不宜拆成两个不相关产品，也不能把论文模型接口与所有公开版本等同。公开模型配置和实际推理代码详见 [LightNav-0.5 源码](../repos/lightnav-0-5.md) 与 [权重](../models/lightnav-0-5.md)。论文中 0.8B 的实验与 [Flash](../../wiki/entities/lightnav-0-5-flash.md) 视频的评测集合不同；未发现作者公开足够证据确认是完全相同权重。

## Wiki

- [ConfluxNav](../../wiki/entities/paper-confluxnav.md) · [LightNav-0.5](../../wiki/entities/lightnav-0-5.md)

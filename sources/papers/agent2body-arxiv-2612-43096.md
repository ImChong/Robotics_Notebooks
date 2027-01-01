# Giving LLM Agents a Body: Zero-Shot Whole-Body Operation of Humanoid Robots

- **原文：** [arXiv:2612.43096v1](https://arxiv.org/abs/2612.43096v1) · [PDF](https://arxiv.org/pdf/2612.43096v1) · [HTML](https://arxiv.org/html/2612.43096v1)，2026-12-27 提交 v1。
- **作者与机构：** Yan Gong、Zheng Chu、Hari Mohan Pandey、Jingrui Hou；Bournemouth University、University of Nottingham Ningbo China、Wuhan University。
- **核对范围：** 15 页 PDF 的正文 §1–6、影响声明、参考文献目录、附录 A–D（操作指南、任务分类、回合示例、完整任务逐项结果）及图表文字；图像未逐像素审核。
- **通读：** 已完成
- **代码：** 论文 §4 链接 https://github.com/yangong23/Agent2Body 。2027-01-01 GitHub connector 返回 404，git ls-remote 无法匿名获取；未取得源码、发行版、许可或可运行评测工件。不能据论文链接断言已开源。依赖 [SONIC 官方代码](https://github.com/NVlabs/GR00T-WholeBodyControl) 和 [LocoManiLab 官方代码](https://github.com/Gamma-Robot/LocoManiLab)，不等于 Agent2Body 实现。
- **证据边界：** §6 明确全部实验为仿真，G1 实机传感器可提供同类观测不代表已部署；无 LLM 本体微调或任务代码不等于无控制器训练。SONIC 已训练并负责平衡、协调和运动跟踪。

## 原文关键证据

- §3 图2与式(1–4)：CLI Agent（Codex 或 OpenCode）用物理单位短命令驱动 Act / See / Feel 接口；50 Hz 生成 SONIC 遥操作格式信号；闭环 reach 固定目标、每拍增量裁剪，停止原因/余差/关节饱和；相机反投影支持 RGB-D 度量查询；手指角度相对同指令空手标定的闭合偏差 ≥10° 作为阻力代理，不是测力。
- §4：MuJoCo LocoManiLab G1 双三指手，13场景，100已见任务、123同场景新任务、11新场景任务，102原子/132组合。已见是 VLA 训练划分，Agent 不使用示范；每任务一次相同初态、新 Agent 会话，平台冻结，官方成功检查；包括 VLA 在内上限是默认控制步数的12倍，Agent 须≤30min墙钟。仿真等待 Agent 推理。VLA 单任务/组合两检查点用2,546/2,558条已见示范训练（XR-1、DM0.5、GR00T使用已发布权重，π0.5按基准训练）。
- §5 表2：Astra 70/100、84/123、9/11，总163/234；Astra-RGB 62/100、61/123、7/11，总130/234；Terra 39/100、56/123、5/11，总100/234；DeepSeek 35/100、34/123、3/11，总72/234。XR-1 86/100、41/123、2/11，总129/234；DM0.5 116、GR00T 104、π0.5 96。新任务原子46/组合77，Astra 25/46、59/77 对比 XR-1 13/46、28/77。默认步数 XR-1重测81.0%、28.5%、9.1%；并非同预算的原榜。
- §5.3–5.6：134个新任务/场景中76项四种VLA全部失败，Astra解决49；门抽屉盖21/23，移物19/25，其他推拉倒水等7/9，抬高30cm仅2/19；17例抬举失败含13例已抬物却未满足持续1s和30cm判据。成功163回合中113含自标纠错共420次；这不是113次因果提升。8,812运动指令55%调手、11%点到点、11%移动、19%姿势/躯干/头部。成功中位29运动指令、37s机器人时间、5min总时间。DeepSeek本地4×H200 vLLM，不等于机载8GB。
- 附录A 操作指南有通用观察/纠错/验收原则（非任务库），RGB版以视觉和本体当尺；DeepSeek附加典型reach和步长提示。附录C抽屉取苹果示例100个运动指令/132秒机器人时间，并不是 API 延迟。

## 逐任务结果独立算术审计（2027-01-01）

用 PyMuPDF 读取 PDF 第12–15页表6，按 E/T/S 三类 ID 坐标定位234唯一行，按八个勾选列横坐标、相对于ID的纵坐标偏移归属结果。得到完整 234×8 布尔矩阵；逐分组结果与表2完全一致。Astra 全部任务 163、XR-1 129，配对仅Astra成功71、仅XR-1成功37；双侧精确 McNemar p=0.001381641。仅123新任务 53/10，p=3.3821685e-8。Astra vs Astra-RGB 同组 29/6，p=0.0001168419；去深度净少23项（非23项全部同向）。新任务+新场景四VLA全失败76项，Astra 49、DeepSeek 14，均与论文相符。仅静态复算报告，不复现作者模型、真实机器人或试验轨迹。

[Wiki 节点](../../wiki/entities/paper-agent2body.md)

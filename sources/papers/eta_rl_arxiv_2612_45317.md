# η₀-RL: Towards General Embodied Intelligence

- **类型：** 技术报告 / paper
- **作者机构：** OpenETA Team；上海创智学院、复旦大学、南京大学、吉林大学、浙江大学。RL训练 Yitong Chen、Jinhao Wu；评测另有 Haocheng Xu；附录 A 列出分工。
- **原文：** [arXiv:2612.45317v1](https://arxiv.org/abs/2612.45317v1) · [PDF](https://arxiv.org/pdf/2612.45317v1)，2026-12-28
- **项目：** https://openmoss.ai/OpenETA-RL/
- **代码：** https://github.com/OpenMOSS/OpenETA-RL （Apache-2.0，固定提交 e55a1800f55b7fb89caf935243fdcf4fb91e8cc1）
- **权重：** https://huggingface.co/OpenMOSS-Team/ETA-RL-27B （Apache-2.0，非 gated，48dbc21926c6951c2905742305ab5f0d68e134f7，safetensors 54,713,606,760 B）；[DSpine drafter](https://huggingface.co/OpenMOSS-Team/ETA-RL-27B-DSpine)（Apache-2.0，非 gated，ead083862a7da17f5c613c9830ddbbf0051187a8，4,051,831,920 B）。
- **核对范围：** 2026-12-30 PDF 18 页全文（§1–5、参考文献、附录 A–F，表1–7及图1–7说明）；官方 README、真机 README、129 个文本实现/配置文件下载，112 Python AST 通过，原始 reward.py 五条离线断言通过；冻结评测 manifest 438/72 项数量核对。未运行完整训练、GPU推理、仿真回放或真机。
- **通读：** 已完成

## 训练

从 Qwen3.8-27B Base 开始（非前作 ETA0 SFT 权重），无真人演示，58→186 tasks（183 标准任务、3 自定义擦拭），约 510K 有效轨迹、436 次 optimizer updates；每 update 64组×8 episodes=512，最多落后4次更新，混合成功失败才使用，非全部51万直接进入梯度。vLLM 异步，FSDP2+Ulysses SP8，BF16前向 FP32主权重，AdamW 1e-6，grad clip1，256K context /250K输出上限。通过自动审核修正提示词与 verifier 不一致、物理/SDK 缺陷；313步因解码崩溃回到294并重置优化器；不是完全无人维护环境或单纯增加奖励。

四个 MCP 边界 observe、set_controller、execute、submit，机器人模型、100Hz telemetry、SDK 可读，私有物体真值与仿真内部状态隔离。默认 OSC，可按任务换关节 PD、IK-PD 或自定义100Hz律，cuRobo 可选。无力传感器平台不使用对应持续力 veto。利用二值成功与安全验证，成功组至少2例才对通过者按输出token加权长度扣分（1:1:5、上限0.1），失败无此惩罚；缺陷轮次正优势归零、负优势放大1.5，质量守恒重分配；token-level TIS上界2与 top32 score centering 校正 off-policy 漂移，episode mean loss，无显式 KL/entropy 。

## 评测口径

- 438任务（183训练过、55同suite未见、200 LIBERO-Pro）×5固定 seed；原始提示词68.2%（两次仿真崩溃剔除），审核提示词但隐藏 verifier 79.7%，审核+criteria 79.3%（Base 11.2%）。不能把79.3说成 Raw；README表下的 raw 总括与论文表1/附录E存在口径差异，采用原文分列。
- LIBERO40 87.0%、RoboCasa47 60.9%、RoboTwin50 66.0%、LIBERO-Pro200 82.2% 为默认审核+criteria；原始提示分别84.5/47.7/44.6/77.9。RoboDojo未见3任务 69.3/28.7/21.3 默认；VLABench未见50 task-track×5次，原始官方提示且 read-only criteria，76.0%（Base24.0%）。491评测任务中308 OOD，不能将438全部称为OOD。
- 五个 harness 各自固定不同87–88任务，非控制变量对比；七个通用视觉/空间/代码基准宏平均74.17→75.44（+1.26pp）。
- Franka三任务各10次 10/10清桌、10/10叠盘、6/10插块，26/30=86.7%；未见双PiPER 7/10抓放、2/10双环汉诺塔、2/10旋瓶盖，11/30=36.7%。后两困难任务有阶段提示；人类判终态。两平台不能直接混成同分布；另有四个单例演示，无统计成功率。

## 代码边界

eta_rl/rl 提供训练核心而非完整原始51万轨迹/集群编排；verdict_to_reward_payload 将 verifier checker error 标为 -999 / infra，区别有效失败0；多区域擦拭可给安全约束下0.5部分奖励而 accuracy仍0（论文主二值叙述之外的实现）。五断言验证成功、失败、checker error、半完成擦拭和力违规；评测 roster 438与72项。同 repo 含 Franka FR3 NUC 1kHz 控制服务、PC2相机/MCP、HIL 检查；1kHz 是底层，不是27B模型推理频率。公开 PiPER 复现部署包未核实；无独立安全认证，软件防护不能代替硬件急停。公开大模型与 drafter 权重未下载。

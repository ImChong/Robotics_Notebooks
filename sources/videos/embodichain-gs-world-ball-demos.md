# EmbodiChain GS-World：四项可微球类动作优化视频

- **类型：** video / 官方仿真 Demo
- **机构：** DexForce（灵巧智能）
- **链接：** [官方 Demo 列表](https://dexforce.github.io/embodichain-site/en/demos/)
- **代码：** [EmbodiChain 平台](https://github.com/DexForce/EmbodiChain)，固定 [7a142b0d](https://github.com/DexForce/EmbodiChain/tree/7a142b0dcd2aa0c4a5e81497048a3f52e291352f)；四球 NDM 的具体模型、数据与优化程序未定位到公开入口。
- **入库日期：** 2026-12-29
- **一句话说明：** 冻结 NDM，借可微接触、飞行/反弹预测，把终点误差反传到预设动作参数，再仿真回放。
- **核对范围：** 官方 Demo 列表与四段可获取的完整 1920×1080 原始 WebM（从头至尾抽帧核对阶段字幕、优化曲线、前后对照和最终回放，乒乓球末帧复核 10/10）；官网神经动力学模型索引；固定 Git 树文件路径。附带技术报告 v2 仅核对相关 §3.1.4、§3.4.2–3.4.3、§4.5.2，并非全文论文收录。
- **通读：** 已完成

## 一手视频证据与时间戳

| 视频 | 时长 | 时间戳与证据 |
|---|---:|---|
| [G1 basketball shot](https://dexforce.github.io/embodichain-site/media/home-v2/videos/gs-world/basketball-shot.full.webm) | 31.233 s | 6 s：篮筐高 3.05 m，初始误差 1.78 m；12–15 s：冻结 NDM 梯度流；21 s：推速 5.88 m/s，出手 7.07 m/s，预测误差从 178.0 cm 降至 <0.01 cm；27–30 s：仿真入网。 |
| [PiPER-X table tennis](https://dexforce.github.io/embodichain-site/media/home-v2/videos/gs-world/table-tennis-bounce.full.webm) | 28.400 s | 6–12 s：拍面倾角决定方向，抬拍速度决定高度；18 s：更新预测；21 s：首拍落点误差 114.9 → 0.016 mm；28.30 s：末帧 10/10 接触，目标高度 25 cm。视频没有完整十拍误差序列。 |
| [H1 curved free kick](https://dexforce.github.io/embodichain-site/media/home-v2/videos/gs-world/football-free-kick.full.webm) | 34.400 s | 12 s：梯度从球门线误差经球体速度/侧旋、足部接触回到助跑角；15–21 s：−53.57° → −42.76°，预测 372.5 → 0.19 cm；24 s：前后对照 3.73 m 与 1.9 mm；27–33 s：侧旋弯曲轨迹绕人墙进入球门。 |
| [PiPER-X bank shot](https://dexforce.github.io/embodichain-site/media/home-v2/videos/gs-world/billiards-bank-shot.full.webm) | 27.533 s | 6–9 s：固定杆速 1.02 m/s；12 s：切点误差与杆角梯度；15–21 s：14.98 → <0.001 mm；24 s：26.50° → 25.64°，母球反弹击红球进角袋。 |

## 技术依据和区分

- [EmbodiChain 技术报告 arXiv:2612.18550v2](https://arxiv.org/abs/2612.18550v2)，2026-12-24 版 59 页，§3.1.4/Fig. 9：GS-World 组合神经运动生成、NDM 和 DexSim 可微 3DGS 渲染；状态、时间及接口语义决定替换参数和梯度是否有效。§3.4.2–3.4.3：训练动力学时使用实测状态、控制和后继状态；部署或控制优化时固定模型权重。
- §4.5.2/Fig. 35/Table 17 报告另一组 Franka 台球任务（两次梯度更新方向和速度偏置，像素误差 48.11 → 4.47，独立仿真回放出库后最近距离 124.46 → 11.16 mm）和双臂抛布；与 PiPER-X 固定杆速案例并非同一实验。
- [官方 Neural Dynamics Models 文档](https://dexforce.github.io/EmbodiChain/main/resources/models/neural_dynamics/index.html) 列出 NeRD、RWM、LeWM、RigidFormer、WorldParticle 等不同模型与梯度支持；不能据此认定四球 NDM 已开源。报告 §3.1.4 明示其组合采用未发表 NDM。
- 全部为作者的预测与仿真回放证据，并非真机误差或成功率统计。没有独立执行四球优化、验证模型精度或复现结果；原始大视频仅以 URL 引用。

## 对 wiki 的映射

- [EmbodiChain](../../wiki/entities/embodichain.md)

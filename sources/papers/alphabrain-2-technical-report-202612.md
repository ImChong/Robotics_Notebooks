# AlphaBrain 2.0: A Brain-Inspired Embodied Foundation Model with Ultra-Long Memory and Safe Control

- **类型：** 原厂技术报告（2026-12-29，72 页）。
- **机构：** 智平方（AI² Robotics）XLab、香港中文大学、哈尔滨工业大学（深圳）、北京大学、西安交通大学、香港科技大学（广州）、香港科技大学。
- **作者：** AI2 Robotics XLab Team；项目负责人 Weiyu Guo；完整贡献及机构名单见第 72 页。
- **原文：** [技术报告 PDF](https://ai2r-files.oss-rg-china-mainland.aliyuncs.com/research/AlphaBrain-2.0-Technical-Report.pdf)
- **arXiv 状态（2026-12-31 核查）：** [`arXiv:2612.45040`](https://arxiv.org/abs/2612.45040)（2026-12-28 提交，作者 `AI2 Robotics XLab Team`）摘要页注明 **`arXiv admin note: This version has been removed by arXiv administrators as the submitter did not have the right to agree to the license at the time of submission`**，`/pdf/2612.45040` 返回 HTTP **404**。
- **项目页：** <https://alphabrain2.ai2robotics.com/>
- **评测代码仓库（2026-12-31 核查）：** [`AlphaBrainGroup/AlphaBrain2_0_RoboCasa365`](../repos/alphabrain2_0_robocasa365.md)（commit `ed90710053`，2026-12-24；RoboCasa365 **eval-only** 推理评测代码；脚本指向的 HF 权重 `AlphaBrain2/AlphaBrain2_0_RoboCasa365` 匿名访问返回 **401**）。
- **核对范围：** 2026-12-29 直接获取原厂 PDF（16,608,153 bytes，SHA256 `338f69f436db18e2cfcc9359f36e0f578b18e9e7ac9c81706675164badf6a099`），通读第 1–72 页，包括 §1–8、公式、图表、参考文献、附录 A.1（表22–24）与贡献名单；并核对官方双语技术博客正文/图表文字及发布状态。2026-12-31 复核 arXiv 移除状态、机器人前瞻媒体报道与新发现的 `AlphaBrainGroup/AlphaBrain2_0_RoboCasa365` 评测代码仓（OSS PDF 当日连接超时，沿用 2026-12-29 SHA256 通读记录）。
- **通读：** 已完成

## 原文要点与定位

- §2（图2–18、表1–5）：AlphaData 对真机遥操作、UMI、Ego2Robot 合成和仿真统一对齐；轨迹/视频/跨模态质量检查并记录拒绝、未评估与可用帧，合格数据通过 AlphaLabel 细粒度标注导出 LeRobot v3。关节限位、FK 残差、重复帧、相机错标均有独立检测；几何校验采用 SAM3、DINOv2 匹配与 EPnP + 轮廓优化，并保留验证帧。合成分支通过 JAX 批量 IK、MuJoCo/Mink 认证、SAM3/ProPainter/Depth Anything 3 与分层深度合成，不代表物理闭环策略成功。
- §3（图19–22、表6–8）：七维语义/动作统计引导固定预算重采样；不同来源的预算固定，基准/语义/动作权重 0.75/0.05/0.20；单任务组限制±5%、单 episode 约 -5%/+10%、每时间步最多两次。受控后训练 RoboTwin DP 7.40→9.20%、π0.5 53.00→54.40%、X-VLA 24.90→33.40%；RoboCasa DP 5.00→9.33%、π0.5 10→12%。并非延长训练预算。
- §4（图23–25、表9–11）：Qwen3-VL-4B-Instruct + 16-block DiT 或探索性的 SNN 动作头，统一 80D state/action 带 mask。DiT 50 步 horizon，标准推理 10 次 Euler 去噪，执行前 16 步（30Hz 时约 0.53s）；RoboTwin 评测改用 20 Euler steps。推理级控制 step/chunk 与底层 30Hz 动作速率不同。Harness 接受子任务文字、每臂3D位姿、主视图2D点、主视图子目标图。
- §4.3：SynapMem 16 个 DiT block 内含 16 head × 64→256→64 的快权重网络，每次从上一调用的状态只读，随后隔离动作噪声的记忆分支使用 1 状态 token +16 寄存器干净前向更新；快权重 8.5M 数值（FP32 约34MB），整个模块 76M 参数。不会把未执行动作或采样噪声写入记忆；固定状态大小不等于精确保留全部历史。
- §4.4–4.5：探索性 SNN 动作头使用两层 GSR、LIF、GRU/FiLM；报告中的 R-STDP 是基于监督动作损失的混合微调，不是无监督在线自主 RL 或已证明的安全约束。DiT 去噪速度路径归一化总变差以执行段与可用维度为准，配合在成功轨迹上校准的 CUSUM，无法检测自信的错误感知。
- §5：Stage1 联合 FM / FAST / subtask loss；Stage2 冻结基座，训练记忆慢权重与寄存器，用 TBPTT、特征缓存和批步计算。76M 模块的快状态与普通模型慢权重区分。
- §6（表13–17、图26–27）：SFT 后 LIBERO 98.3%、LIBERO-Plus 9,334/10,030=93.06%；RoboTwin 93.22%（10,000 episodes）；RoboCasa365 non-agent 64.7%（7,500 episodes）；RoboDojo non-agent score 50.87、SR 46.83%（6,300 episodes）。AlphaBot 2 八项 10 trials/task 平均 77.50%（62/80），π0.5 58.75%、GR00T N1.7 53.75%。七阶段调饮任务十次平均完成6.1/7=87.14%，不是整任务成功率。
- §7（表18–21、图28–30）：未见任务 ABC-130k 97 条 held-out，Joint F1 43.2 对比 21.1；自有50条，77.6 或 LoRA 后83.6。匹配预算记忆套件 normalized success 2.43×，无 Stage2 1.80×、每步重置0.41×。单卡 16,384 次调用历史延迟/显存平坦，但表20每调用为无记忆1.96×延迟、相同峰值显存；Stage2 2.8×来自缓存/批步，不是推理加速。三类空间条件一起约1.01×调用延迟；自生子任务2.20×。图30是系统测时，非连续真机2.4小时任务成功证明。
- 附录 A.1：20 任务族、23 场景、35 物体超类，含明确其他类别；第72页列明贡献。

## 局限

报告本身已于 2026-12-29 读完；2026-12-31 核查显示 `arXiv:2612.45040` 已被管理员因提交许可权限问题移除（PDF 404）。官方已于 2026-12-24 公开 RoboCasa365 **eval-only** 推理评测仓 [`AlphaBrainGroup/AlphaBrain2_0_RoboCasa365`](../repos/alphabrain2_0_robocasa365.md)，但**无训练代码**且指向的 HF 权重匿名访问返回 401，故仍不能完成端到端权重复现。此前 `AlphaBrainGroup/AlphaBrain`、NeuroVLA 是相关旧代项目而非本代可直接部署实现。报告结果均作者自评，表16明确为非 agent 路径，基准外部比较截至12月23日；2026-12-31 复查 RoboTwin / RoboDojo / RoboCasa 公开榜单页面均未检索到 AlphaBrain 条目。未执行策略推理或真机操作。

## Wiki 映射

- [AlphaBrain 2.0](../../wiki/entities/paper-alphabrain-2.md)
- [机器人前瞻报道核验（2026-12-31）](../blogs/wechat_robotics_forward_alphabrain2_2026-12-31.md)

# MF-OPD: On-Policy Distillation for Multi-Task Flow VLAs

- **作者：** Yifan Chang、Jiangnan Shao、Xiaofeng Wang、Guosheng Zhao、Xinyu Zhou、Hengtao Li、Boyuan Wang、Guan Huang、Zheng Zhu、Xingang Wang
- **机构：** 中国科学院自动化研究所（CASIA）、极佳视界（GigaAI）、香港科技大学（广州）（HKUST-GZ）、中国科学院大学（UCAS）、清华大学（THU）
- **原文：** <https://arxiv.org/abs/2612.41128v1>
- **PDF：** <https://arxiv.org/pdf/2612.41128v1>
- **HTML：** <https://arxiv.org/html/2612.41128v1>
- **TeX source：** <https://arxiv.org/src/2612.41128v1>
- **核对范围：** 2026-12-27，唯一公开版本 v1（2026-12-24），9 页完整 PDF 正文及 HTML 的 §1–5、式 (1)–(13)、算法 1、表 1–3、图 1–5 正文及图注、参考文献；另外核对 v1 官方 TeX 压缩包文件清单及 main.tex。§4.1、§4.6 两处引用 Appendix，但 PDF/HTML/TeX 均未包含附录内容，未找到独立补充材料。缺失的任务超参数、扰动量化、置信分布及其他实验细节待公开，故不得声称完整原文已读完。
- **通读：** 未完成

## 原文摘记

- §3.1–2：输入固定多视角 RGB+本体状态+语言指令，输出连续动作块 p×d_a。流匹配确定性 Euler 更新无可直接计算的逐步密度；借鉴 ReinFlow，每一步训练加入可学习各向同性高斯噪声，均值为 a^k−Δτ v_student。学生、教师共用初始高斯 prior；轨迹联合 reverse KL 可按条件 transition 分解。确定性教师无方差，用同一学生 σ_k：式 (10) 逐步 KL 简化为 Δτ²/(2σ_k²)||v_student−v_teacher||²。教师在学生当前的中间 flow state 求速度，不是用教师自行采样的整条轨迹；对 a^k stop-grad。此处是轨迹 KL 代理，不直接求终端动作分布 KL；推理去掉 σ 噪声头，保留原 deterministic ODE 采样。
- §3.3–4、Algorithm 1：先冻结各独立技能 teacher，定期以 student checkpoint 在环境采集，仅存 o=(多视角 RGB、本体、语言)，不存环境奖励；混合原 demo 和 student 访问观测，按任务指令 hard-route 至对应 teacher。每次更新重采当前 student 的去噪链。环境状态分布可能滞后（非实时完整在线 on-policy RL），但去噪链监督以当前 student 为条件。
- TCW：固定初始噪声和 flow time，Q 次轻量图像扰动（亮度、Gaussian noise、pixel shift；Fig.5 另示意 color jitter），取教师速度预测跨扰动的逐维方差均值 u，权重 w=exp(−βu/u₀)，u₀ 从成功 holdout rollout 校准，任务级 β；每个 o 仅算一次 w 并用于全部 K 步。是局部敏感性代理，不是校准成功概率；附录缺失，未核实扰动量化/方差头边界或完整配置。论文 Eq.13 用固定 β 的表述，§4.1 又写 u₀ 和 β 按任务；按实列明。
- §4.1：同 π₀.₅ 骨干，AdamW β1=.9 β2=.95、LR 1e−5、batch 32 per GPU、20k steps，R=5 采集轮、Q=5，推理 10 denoising steps、chunk length 50；Joint SFT 对照 50k steps。论文没有控制周期/实测模型推理延时，不据此换算 Hz。
- Table 1：RoboTwin2.0 Hard 四任务每项100 rollouts、108/119/259/300 steps 任务（pick_dual_bottles / place_phone_stand / put_object_cabinet / stack_blocks_two）。MF-OPD 84/72/86/79，均值 80.3%；独立专家 81/76/86/80，80.8%；π₀.₅ 多任务 61.0%，Joint SFT 64.8%，Off-Policy Distillation 71.8%。因此摘要 19.3% 指比 π₀.₅ 基线高 19.3 个百分点，而不是相对增长。
- Table 2：AgileX PiPER 6DoF 单臂夹爪真机，Scan QR / Pour Chips / Sweep Trash，训练每任务 100–200 demonstrations；每方法每任务20 trials。MF-OPD 80/85/75%，平均 80.0%=48/60；独立专家 90/85/90%，88.3%；π₀.₅ 43.3%、Joint SFT 46.7%、Off-Policy Distillation 51.7%。相对 π₀.₅ +36.7 个百分点、相对两后训练对照 +33.3/+28.3 pp，不是比例或新任务零样本成功率。图3演示同一 checkpoint，结束 episode 后人工切语言指令并重新摆物，不是一条全自动长程三任务链。
- Table 3：移除 OOB 真机平均 53.3%，移除 TCW 73.3%，完整 80.0%。Fig.4 累积旧观测比每轮替换更好，Append R=3 到 80% 且后续稳定，Refresh 最大约70%。
- §5：有限任务的技能融合，可复用单一策略，不意味着训练无需机器人试验或教师成本，依赖已训练的各任务教师及学生的定期 rollout。没有人工扰动下置信指标的独立校准证据。

## 开放及附录核查

arXiv abs 页无作者项目/仓库/权重入口；以完整标题、项目名、作者与 GigaAI 查公开网页，未发现可核定官方训练代码、checkpoint 或独立补充。官方 TeX tar 清单仅 main.tex、AAAI 样式/参考文献与五个图文件；main.tex 在参考文献后结束，无附录或有效附录 input/include。§4.1 明言 additional details provided in Appendix，§4.6 将扰动强度和置信分布留给 Appendix，以上缺失待复核。不能用第三方论文收录仓替代作者源码。

## 对 wiki 的映射

- [MF-OPD](../../wiki/entities/paper-mf-opd.md)

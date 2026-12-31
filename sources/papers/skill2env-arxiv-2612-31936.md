# Skill2Env: Reinforcing Agents with Collective Skills

- **原文：** [arXiv:2612.31936v1](https://arxiv.org/abs/2612.31936v1) · [PDF](https://arxiv.org/pdf/2612.31936v1)，2026-12-19。
- **作者：** Binfeng Xu、Jian Hu、Hao Zhang、Shaokun Zhang、Yifan Zhang、Michael Demoret、Jan Kautz、Yi Dong。
- **机构：** 英伟达（NVIDIA）。
- **代码：** [NVlabs/Skill2Env](https://github.com/NVlabs/Skill2Env)，另见[代码核查](../repos/nvlabs-skill2env.md)。
- **数据：** [Harbor Hub](https://hub.harborframework.com/datasets/skill2env/skill2env)，另见[数据版本核查](../datasets/skill2env-harbor.md)。
- **核对范围：** 20 页 v1 PDF 全文（§1–6、图 1–5、表 1–4、参考文献及附录 A–D，含完整任务示例、judge 模板、训练配置、评测命令）；2026-12-31 核读。
- **通读：** 已完成

## 核心摘录（归纳）

1. §3：从公开 GitHub Agent Skills 抓取 5k+，去重、许可及安全筛查后约 3.4k；排除依赖真实设备、账号或副作用的任务。Planner 将 Skill 分解为工作流并规划资产和判据，宿主采样六轴，Creator 在容器中生成初始世界、指令、测试、rubric、参考解；固定测试后再生成参考解。独立宿主静态检查、锁定基础镜像 digest、Oracle 满分、NOP 零分后产出 Harbor 任务。13 域标签来自 GPT-5.6 Sol，比较数据集最多抽样 300 项；不是人工测全球需求。
2. §3.3/脚注：论文实验集 7,971 任务，GPT-5.6 Sol xhigh 生成 API 成本超过 9 万美元；公开初始数据因法律及来源筛查原因使用同管线 Kimi-K3-max 重新生成，不能与实验集视为同一数据。源 Skill TF-IDF 检索 top-1 73.2%、top-10 94.6%；仅 rubric top-1 68.5%，反映文本关联而非任务可解率。
3. §4 与表 4：Qwen3.8-27B 从原始 checkpoint 开始，用 2,400 个随机任务训练一 epoch；DPPO 8 prompts×8 rollouts、300 updates，FlashREINFORCE 变体 16×16、150 updates，后者 Dr. GRPO 不除奖励标准差，按 trace 均值二元 KL 门控（0.01）、按 trace 长度归一。DPPO token KL 阈值 0.05；两者无 KL penalty/entropy bonus。Molt+Polar 以 Pi 原生 harness、rootless Apptainer、vLLM 采样 token/log-prob、prefix merging 构建训练 trace。150 步并非少于 DPPO 一半 rollout 或算力。
4. §5 表 1：五次试验 pass@1，基座/DPPO outcome/DPPO outcome+rubric/FlashREINFORCE outcome 的 TB2.1 分别 49.4/54.1/50.1/58.4；79 项手工核验 S2EBench 的严格 pass 33.4/37.7/34.7/40.5，均分 56.6/75.1/63.6/78.5。rubric 奖励是结果奖励加 0.2×judge score/5，judge 分数整数 −5 到 5。作者明确指出未经调参的 additive rubric 使结果指标落后，但配对 200 条轨迹的 judge 行为偏好相对基座从 outcome-only 54.5% 到 rubric 73.0%；不是人工行为评审。GLM-5.3 教师 SFT 对 Qwen3.5-4B 造成 TB2.1 18.7→3.4，不能把更强教师当作稳定改进保证。
5. 附录 A–D 给出真实 Skill 到合成 Git 仓库任务的例子，judge 只看轨迹/规则而非完整文件系统，要求证据而非自报；论文评测 Harbor 0.22.0 / Pi 0.84.2 和公开生成包 Harbor 0.16.0 的版本差要保留。所有结果为终端 Agent，不涉及机器人物理仿真或真机。

## 对 wiki 的映射

- [Skill2Env](../../wiki/entities/paper-skill2env.md)

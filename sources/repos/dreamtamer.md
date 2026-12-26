# DreamTamer 实现与权重

- **类型：** repo
- **链接：** https://github.com/robbyant-research/DreamTamer
- **提交：** `ce24e5282f7bac7af3564ee60626c4922ecca12d`，2026-12-26 查询，tree 1108 项
- **许可证：** 自有代码 MIT；基座/第三方独立许可，不把 adapters 全部标 MIT
- **项目：** https://robbyant-research.github.io/DreamTamer-projpage/
- **论文：** https://arxiv.org/abs/2612.39173
- **权重：** https://huggingface.co/Robbyant-Research/DreamTamer，revision `88f76031c49155682d3aacadd411e4d114fe3859`，非 gated，仅 trained adapter/encoder
- **核对范围：** README、example DreamDojo README，main.py/runner/train.py/runner/rl/trainer.py 实际入口、advantage/loss/timesteps/joint reward、3个公开 YAML，HF model card/文件列表、paper_eval.py 入口，未逐个阅读全部 third_party 文件或运行模型。
- **映射：** [DreamTamer](../../wiki/entities/paper-dreamtamer.md)、[论文](../papers/dreamtamer_arxiv_2612_39173.md)、[项目](../sites/dreamtamer.md)

## 运行路径与配置
- `torchrun ... main.py --mode train --config_file configs/rl/genie.yaml` → runner.train.train 构建 backend/reward、fixed TimestepSampler/transition_weights、Trainer。每条件各 rank shards 16 branches，并分布式 gather。
- Trainer._collect 共享 condition、sampler.sample → backend.prefix(seed,timestep) → sample_action/finish prediction → score group → downside_advantages。Trainer.update 计算选定 step Gaussian logprob、reference 与 policy_loss clipped ratio + KL，进行 backward/optimizer。select_best 保存 trainable params、validation context。
- adv uses population std for logging, fixed centered reward minus downside penalty then clip±5；timesteps calibration population std (paper Eq5 sample std，固定G通常只差共同因子)，candidate set 固定有限区间，Genie indices0–6 / 15 steps，DreamDojo 0–25/35，Ctrl-World0–43/50，非所有步均随机。transition_weights 按候选 dt max/inverse/noise weights。
- JointReward SAM3/CoWTracker，cached GT anchors，跨 branch 共同支持、对 invalid FDCE 拒绝并补取条件；公开 config Genie/DreamDojo raw reward = .4 visual+.6 normalized motion (1−clip(error/100,0,1))，不是简单统一 Rsim−λFDCE。Ctrl-World dynamics_weight0，仅similarity；Adam vs Muon，Ctrl-World 7200更新、KL .001；Genie/DreamDojo .1。
- 推理官方 `examples/genie/infer.py --case ... --checkpoint ...` 需额外 base checkpoint；DreamDojo 48×384 action conditions 中 147–168 columns 为四帧归一化动作差，初始20D state row0 columns0–19；4 native35-step UniPC chunks，49 frames at7.5FPS，最终图像反馈，不是闭环执行 robot actions。paper_eval.py 评估条件/seed panel。
- HF card：Genie55.1M/220.4MB、DreamDojo94.6M/378.5MB、CtrlWorld28.7M/114.9MB，未下载，官方 SHA-256 在 model card。Genie CC BY-NC-SA4 + Apache组件；DreamDojo NVIDIA Open Model License（Built on NVIDIA Cosmos）、CtrlWorld MIT/SVD Stability AI Community。Base 权重和训练数据不重新分发。

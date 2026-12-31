# Gamma-Zero 推理与仿真评测

- **原文：** [固定源码 b9dacb77707760ffa8b831f18464ab053128b71f](https://github.com/Gamma-Robot/Gamma-Zero/tree/b9dacb77707760ffa8b831f18464ab053128b71f)
- **论文：** https://arxiv.org/abs/2612.44265
- **项目：** https://gamma0-robotics.github.io/
- **权重：** [固定 HF revision](https://huggingface.co/GammaRobotics/Gamma-Zero/tree/7ab351e267cd6ac5b8020b2c37bb0917339d0ef2)
- **许可：** CC BY-NC 4.0 代码及文档；FastWAM MIT、Wan2.2 Apache-2.0、SONIC NVIDIA Open Model License 等单独约束，模型权重依第三方及发布方条款，不等于商用授权。
- **核对范围：** 固定 repo 文件树、README/ARTIFACTS/两仿真指南、LICENSE、第三方说明、run.sh/benchmark/run_eval.py，两 benchmark policy/serve/verify；核心 GammaZero/Normalizer/attention mask、proprio、sampling、motion DiT、kinematics、architecture 与 inference JSON。39 Python AST，3原入口route断言，4组episode CSV/score CSV 548行逐项重算。未运行完整日志/hash验证、模型、GPU、仿真和真机。
- **通读：** 未完成
- **映射：** [Gamma-Zero](../../wiki/entities/paper-gamma-zero.md) · [论文](../papers/gamma-zero-2612-44265.md) · [项目](../sites/gamma-zero-project.md)

## 发布版接口

run.sh → benchmark/run_eval.py route → benchmark/humanoidarena 或 locomanilab run_eval/server/policy。Policy.step/predict 接收 RGB、状态（38维本体：腕18、根tilt6、手14）、预计算 prompt；VAE encode 当前图像；sample_joint HORIZON48，action 32（双腕18、两手各7）、motion 64（SONIC latent），视频4 latent 帧。GammaZero.velocities 加 propr token 到 video/action context，motion 无直接文本/本体/图像 context；build_attention_mask 采样实现与论文信息流吻合。循环每步都调用 velocity，当前观测 latent 每步 pin；Arena 默认执行20步前缀，14手通道投影闭合值产生2个二值夹爪，返回 latent64_chunk (66列)；LocoManiLab 使用 SONIC v1.1 单独仿真安装和官方 sim_client.py。Arena 单任务去噪8/10/15步，multi 10；LocoManiLab inference.json 10步、1.0416667Hz 请求频率、action_horizon64；不能误作第三个网络每20Hz运行。论文真机使用 ECHO50Hz，而公开 repo 仅仿真验证入口，不等于 ECHO 真机部署。
  
## 可复核的归档数字

从固定版本的 episodes.csv 逐组聚合，与 scores.csv 的成功数和 trials 对比：single/multi 7+7行完全一致，357/420、314/420；atomic/compositional 252+282 行完全一致；去掉 DR 后234任务、3340回合等权49.316239%，seen85.1、unseen23.495935、unseen scene12.727273。全部归档10,180回合包含DR，公开视频9,382条（Arena每任务每seed一条）。这只是归档一致性，不是重新运行物理或独立评测。

## 2026-12-31 仓库更新核查

[新 HEAD db48cebcb66797c52d984ad31fa583d2598f9158](https://github.com/Gamma-Robot/Gamma-Zero/commit/db48cebcb66797c52d984ad31fa583d2598f9158) 与此前固定提交的完整 GitHub compare 仅一提交，修改 README、SHA256SUMS、新增微信群二维码图；未改变推理、权重或真实机器人部署接口。原源码评估结论不变。

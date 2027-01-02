---
type: source
title: DIVER official implementation
url: https://github.com/adept-thu/DIVER
accessed: 2027-01-02
---
# DIVER 官方代码核查

- **仓库：** [main](https://github.com/adept-thu/DIVER/tree/351530aca4903c24a9e42f137cd899f183451c07)；[nusc](https://github.com/adept-thu/DIVER/tree/nusc)（核查内容 ce409c22fb6ae2fab78ca3b3b0cc43f1d9df5956）。
- **论文：** [arXiv:2507.04049v5](https://arxiv.org/pdf/2507.04049v5)；[精读](../papers/diver-arxiv-2507-04049.md)。
- **核对范围：** 两分支文件树、README、Bench2Drive/nuScenes 快速开始、DIVER 配置、两份 DriveStyleMotionPlanningHead 核心 forward/loss/post_process 与奖励，主分支 decoder、CARLA agent、公开权重索引与许可证。未读取全部上游仿真依赖、未下载大模型/数据、未在 GPU/CARLA 执行；本归档不标完整源码通读。
- **权重：** [nuScenes](https://huggingface.co/ZI-YING/DIVER_NuScenes) iter_11720.pth 1,097,886,547 B，LFS oid be0ba71adff21589c34979d216ac7bfb07e2e5bb4f67c257edde3d53f0ccaea1；[Bench2Drive](https://huggingface.co/ZI-YING/DIVER_Bench2Drive) iter_156512.pth 1,098,668,621 B，oid 2709563fca551c6f8a50581414aefb2adc0831ecc1ec4163915246f443219b4e。仅 HF 文件树元数据核对，未下载校验内容，两个仓库均未声明权重许可。
- **许可证：** nusc 根 MIT（保留 SparseDrive 原署名）；main 根未见 LICENSE，leaderboard 与 scenario_runner 子目录各有许可证，不能宣称整个 main/所有权重 MIT。
- **重要复现差异：** main 的 `adzoo/sparsedrive/configs/DIVER_small_b2d_stage2_targetpoint_multiplan.py` 和 nusc 的 `projects/configs/DIVER_small_stage2.py` 都使用 `DriveStyleMotionPlanningHead`；调用 `diff_PPO_loss_planning`。两分支公开函数用 no_grad 计算候选之间距离、安全奖励和固定 `map_reward=1`，再以 `1+mean(total_reward)` 乘去噪重建损失。可见实现没有论文 Eq.13–14 组内标准化策略优势、old/ref 比率裁剪/KL；不能称当前公开函数是完整论文 GRPO，未找到 NAVSIM v1/v2 专用实现。main forward return 前有未注释 pdb.set_trace()。nusc quickstart 测试 config `diver_small_stage2_roboAD.py` 未在该分支文件树找到；训练 config 存在但 stage2 checkpoint 另需准备。没有替作者修改。
- **运行入口：** [Bench2Drive Quick Start](https://github.com/adept-thu/DIVER/blob/351530aca4903c24a9e42f137cd899f183451c07/docs/b2d_quick_start.md)，[nuScenes Quick Start](https://github.com/adept-thu/DIVER/blob/351530aca4903c24a9e42f137cd899f183451c07/docs/nus_quick_start.md)。前者 CARLA 0.9.15，后者 Python3.8、torch1.11/CUDA11.3、mmcv1.7.2、CUDA 扩展、K-means anchors，训练8卡。代码配置产生六个未来点与六种模式。
- **静态核查：** main 24 个实际 Python 源文件 AST 通过，另两项为仓库符号链接（mode120000）并非 Python 正文；nusc 2 个核心 Python 文件 AST 通过。不能据此证明可运行。公开奖励近似与论文优化目标必须区分。

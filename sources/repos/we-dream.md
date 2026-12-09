# YueWangWE/WE-Dream：人形世界–动作模型训练与部署 | Humanoid World-Action Model Training and Deployment

- **类型：** repo
- **仓库：** [YueWangWE/WE-Dream](https://github.com/YueWangWE/WE-Dream)
- **核对版本：** [2cc2a2a](https://github.com/YueWangWE/WE-Dream/tree/2cc2a2acbed3bc3c99048d331b4d32e2dbe2ab79)
- **许可：** 本仓库代码 MIT，第三方组件另有许可。权重及数据按各 Hugging Face 页面条款；EgoWE 未随公开数据发布。
- **配套：** [论文归档](../papers/we_dream_arxiv_2612_10741.md) · [项目和演示](https://yuewangwe.github.io/WE-Dream/) · [模型集合](https://huggingface.co/collections/we-dream/we-dream-models-6aefa87e77183066b341aabe) · [数据集合](https://huggingface.co/collections/we-dream/we-dream-datasets-6aefa87f87f725ebce22448b) · [G1 策略权重](https://huggingface.co/we-dream/posttrain-g1-latent-10kh) · [G1 后训练数据](https://huggingface.co/datasets/we-dream/g1-post-training-dataset)。

| 入口 | 源码职责 |
|---|---|
| `scripts/train/pretrain_latent.sh`、`scripts/train/finetune_g1.sh` | Slurm 启动约 2k 小时预训练示例，以及从 10k 检查点适配 G1 的示例。 |
| `scripts/serve/serve.sh` | 按 RTC FP8 / 普通 FP8 / BF16 选择服务入口与预热路径。RTC 默认 4 次 DiT 计算调度，不等于仅 4 次求解器更新。 |
| `scripts/serve/g1_sonic_server_rtc.py` | 解析观测及 RTC 参数，调用 `lazy_joint_forward_rtc`，把动作块和缓存换窗预告返回客户端。 |
| `groot/vla/model/we_dream/action_head/wan_flow_matching_action_tf.py` | stride1 动作推理路径以真实画面更新缓存，在动作去噪时沿用已承诺的重叠前缀。 |
| `scripts/serve/g1_sonic_client_rtc.py` | 分离定频令牌发布和后台推理，接收新块后扣掉已经执行的重叠步；旧块用尽时持位。 |
| `scripts/serve/g1_sonic_test_client.py` | 录制观测回放的开环误差；不连接真机。 |

核对的 G1 权重版本为 `3a2cda07d614e007fc43ab19c4d0f8681bc0dde9`，真机数据版本为 `506c0804e1ea4c5dfae69e5a4af8275fa4f1101b`；两者模型卡或数据卡标注 MIT，下载需接受访问条款。预训练数据总览可公开浏览，具体上游数据的条款另查。

本次运行了官方启动脚本的三种 `DRY_RUN` 参数预览，仅验证实际入口与预设选择，没有执行 GPU、仿真或真机。

- **对 wiki 的映射：** [WE-Dream](../../wiki/entities/paper-we-dream.md)

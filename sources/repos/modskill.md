# ModSkill 官方训练与评测源码

- **仓库：** [yh2371/ModSkill](https://github.com/yh2371/ModSkill)
- **固定版本：** [7a0b964a3735ee71bb845592de670c687e0c4568](https://github.com/yh2371/ModSkill/tree/7a0b964a3735ee71bb845592de670c687e0c4568)，2025-12-23。
- **许可：** 固定版本根目录 `LICENSE` 为 BSD 3-Clause Clear License。AMASS、SMPL 与外部资产分别适用各自的条款。
- **核对范围：** 2026-12-30 阅读 README 安装、数据、训练和评测说明、Hydra 入口、独立训练和评测配置，以及模拟环境、部位网络和生成采样调用链。未执行完整训练或评测。
- **通读：** 已完成

## 启动入口对应关系

- README 的训练和评测都走 `modskill/run_hydra.py`。示例选择 `learning=im_pnn_bigger` 和 `env=env_im_pnn`。训练示例另指定 `robot=smpl_humanoid`，评测传 `test=True im_eval=True env.obs_v=6`。
- 入口构造 rl_games Runner，注册 `im_amp` 对应的 `IMAmpAgent` 与 `IMAMPPlayerContinuous`，再 `load`、`reset`、`run`。环境注册名 `rlgpu`，`create_rlgpu_env` 请求 `parse_task` 构造 `HumanoidIm`，由动作库提供参考状态。
- `learning/amp_network_pnn_builder.py` 的 `AMPModSkillNetworkBuilder.Network.eval_actor` 送观测进入 `learning/modskill_network.py`。部位特征归一化后由各自 actor 生成动作，再用 `torch.cat` 拼接。评测 player 执行动作步进，在 `_post_step` 收集轨迹统计。
- 生成采样需要相应配置。仓库的 `env_im_generative_test.yaml` 启用 `auto_pmcp_generative`。`IMAmpAgent.update_training_data` 在该分支传入失败键给 `GenerativeAdaptiveSampling.generate_and_add_motions`。

## 软件和数据边界

- 入口导入 `isaacgym` 和 `phc.*`，Hydra 的配置路径写作 `../phc/data/cfg`。该提交检出的配置和实现位于 `modskill/`，根目录无 `phc/`。部署前须核对 PHC 依赖、命名空间与配置路径，README 示例的可执行性未在此环境验证。
- `download_data.sh` 提供外部数据文件和预训练权重的下载入口。README 将 AMASS 训练和测试文件准备指向 PHC。未下载所有资产，未执行 Isaac Gym 或 GPU 流程。

- [官方项目页归档](../sites/modskill.md) · [论文归档](../papers/bfm_awesome_modskill_arxiv_2502_14140.md) · [Wiki 实体](../../wiki/entities/paper-bfm-16-modskill.md)

# Versal 官方代码、模型与基准

- **类型：** repo / models
- **代码：** https://github.com/LatentVerseTech/Versal
- **版本：** 44f5aa877339f0c2ee2d52819af3cdaae50f8e04（2026-12-25 实查）
- **报告：** https://latentversetech.com/assets/docs/versal_technical_report.pdf
- **官网：** https://latentversetech.com/blog/versal.html
- **基准：** https://github.com/LatentVerseTech/VersalScope
- **核对范围：** README、USAGE、ENVIRONMENT、三份模型卡及三类 agent skills，inference/loader.py、inferencer.py、act_decoder.py、web/server.py、data/action_space.py、train/posttrain.py、数据适配与训练入口、VersalScope README与HF三仓公开API元数据；121 Python AST通过，未跑GPU。
- **通读：** 已完成

## 实际模型资源

| HF（具体 revision） | safetensors 实际公开元数据 | 说明 |
|---|---|---|
| [versal4b](https://huggingface.co/LatentVerseTech/versal4b) 6416545fcd93e8f1521ac8f63e90aee86e26e3d1 | 3 shards约11.34GB BF16 (5.67B存储参数) | README标~12GB显存 |
| [versal9b](https://huggingface.co/LatentVerseTech/versal9b) ddce17e3543c4ed3877619afc312e7bdc8b34474 | single model.safetensors 38.095GB，HF标F32 (9.52B存储参数) | 与模型卡的BF16描述不同；loader逐tensor加载时转BF16；不把文件大小当显存 |
| [versal16b](https://huggingface.co/LatentVerseTech/versal16b) 9e9dfdaaa3db08f17129a3e9cc352ba6981c9c10 | 9 BF16 shards约37.42GB另AE0.335GB | README标~40GB显存 |

三仓 private=false、gated=false、CC BY-NC 4.0。仅查询公开文件元数据、未下载大型权重；代码亦CC BY-NC 4.0，商用需许可。模型名不等于存储参数数目。

## 运行入口与约束

- `python -m web.server --autoload ...` 是本地 Web Studio；POST /api/predict_action → VersalWebState.predict_action → VersalEngine.predict_action → Flash engine 或 interleave_inference_action_sequence → 50×38 normalized chunk。UI缺省 intrinsic/proprio 可为示例，实际机器人必须使用实测输入。
- `VersalEngine.decode_action_chunk` 使用 checkpoint action_stats.json 反归一化，默认 camera branch 还原绝对头相机系TCP，wrist需4×4 wrist extrinsics；`data/action_space.py` 的 `eef_slot_to_camera` 用固定query姿态，不对增量累加。Rot6D前两**行**。还需目标机械臂IK、TCP偏置与安全体检才能执行，Web Studio不负责真机控制。
- `scripts/posttrain_versal{4b,9b,16b}.sh`、`train/posttrain.py` FSDP，VerseFlow Lance episodes/frames、子任务边界、mask、共享38/20、50步；复用 checkpoint q01/q99 和0.1 text drop。
- Flash需CUDA13、nvcc、C++17、fla-core==0.5.2；四RGB尺寸匹配等条件不足时回退 Standard，需检查实际 speed_mode。16B默认 Standard；可单独 generate_image，但动作推理只1次Dorsal。
- VersalScope另仓：README列 `python -m versalscope serve-demo --mode hold` 模板、WebSocket 25Hz/E16，IsaacSim/IsaacLab/cuRobo、RoboDojo资产，Franka/Tianji资产捆绑，`eval` 和 `score`；未下载或运行整个 benchmark。

- [报告归档](../papers/versal_technical_report_202612.md)
- [博客/API归档](../sites/versal.md)
- [wiki 实体](../../wiki/entities/paper-versal.md)

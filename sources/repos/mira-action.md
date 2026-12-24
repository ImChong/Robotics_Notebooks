# ZeyuanHe/Mira-action 官方实现

- **代码：** <https://github.com/ZeyuanHe/Mira-action>
- **固定提交：** 42bc4c607d89838ce6489cd17a877e92f3728099
- **项目页：** <https://vast-eden.ai/?p=mira-action>
- **论文：** <https://arxiv.org/abs/2612.36781>
- **权重：** <https://huggingface.co/ZeyuanHE/Mira-Action>（模型卡固定 ef57eab014d423ea76cdb2c58073d7d6cb3d9a20）
- **许可：** 自有源码 MIT；THIRD_PARTY.md、nvdiffrast patch 的 NVIDIA 许可另行限制非商业研究用途。HF 编码器文件 Apache-2.0，模型卡未统一标注明确 checkpoint 许可证。
- **核对范围：** 公开仓 README、docs/data.md、THIRD_PARTY.md、pyproject、src/mira_action 下 eval/protocol/model/train、robotwin/observation/rollout/neural、solver/core/actions/contract、finetune.yaml 主要可执行路径，以及 HF 模型卡和文件清单。未逐行通读所有第三方衍生模型层、未下载数十 GB 权重、未运行 GPU 及全部模拟器。
- **通读：** 已完成

## 复现入口与证据

代码提供 RoboTwin clean 数据采集（400 seeds、8 tasks），固定 800 随机评测；数据文档为 15 Hz HDF5 RGB/CCM/valid，九帧窗口 0,4,…,32 偏移；训练入口默认 BF16、FSDP、batch 42/GPU、5 epoch，以 pretrained.pt 初始化。HF 仓公开 pretrained.pt、robotwin.pt、neural_decoder.pt、VAE 与 text encoder、tokenizer（模型 API 文件仓合计约 54.8 GB，不是单检查点内存）。整套预训练数据及全部跨本体真机流水线未核实发布。

CPU 实测命令 `PYTHONPATH=src python3 -B -m mira_action.eval --list --limit 2` 成功列出 adjust_bottle seed 6800000、beat_block_hammer seed 6810000，未导入模型或执行仿真。GPU 使用 `--method solver --wan robotwin.pt` 或 `--method neural --wan robotwin.pt --decoder neural_decoder.pt`；`--capture-only` 仅预览，不能宣称成功率。

`model.Policy.predict`：三视角 3×240×320×3 转双 384×320 mosaic，九帧、10 个视频去噪步；原生 CCM 9×3×240×320×3。神经 IDM 16 去噪步生成 9×14；solver/contract 定义 q0 16 与 9×16 状态路径、8×16 delta、9×14 绝对目标，solver 针对 ALOHA 几何用 nvdiffrast_acc64。动作索引 0–5/7–12 左右臂 rad，6/13 夹爪归一化指令，非 EEF delta。每块未来八节点间距 4/15 秒；控制器有插值、实际反馈与原生成功判定。当前 CCM 使用模拟器当前场景几何判断遮挡，未来 solver 不使用真实未来场景。

- [论文](../papers/mira_action_arxiv_2612_36781.md)
- [项目页](../sites/mira-action-official.md)

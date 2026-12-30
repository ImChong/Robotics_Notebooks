# Look Ahead Together 源码与评估

- **原文：** [固定提交90b970b9037e4c4fdb42e9f08fbf6ca740c05dec](https://github.com/y-y-sheng/Look-Ahead-Together-Act-Locally/tree/90b970b9037e4c4fdb42e9f08fbf6ca740c05dec)
- **论文：** https://arxiv.org/abs/2612.45387
- **模型/数据：** [模型](https://huggingface.co/YuYangSheng/Look-Ahead-Together-Act-Locally) · [数据](https://huggingface.co/datasets/YuYangSheng/Look-Ahead-Together-Act-Locally)
- **核对范围：** README、details/eval、第三方许可、run/入口、BrainPredictor、GuidanceAdapters、ArmRunner、train_expert stage切换及 tests/test_units；25 个下载Python源静态AST通过。原始CPU测试需要torch/transformers，本机缺torch，未运行原始测试/训练/仿真/硬件。三项独立通信预算计算复核，不冒充源码测试。
- **通读：** 未完成
- **映射：** [Look Ahead Together](../../wiki/entities/paper-look-ahead-together.md) · [论文](../papers/look-ahead-together-2612-45387.md) · [项目](../sites/look-ahead-together-project.md)

代码MIT；VGGT权重为CC BY-NC 4.0、Brain mixed许可，需审计。公开仓库说明只覆盖RoboFactory实验。run/01_data.sh处理数据与校验相机，run/02_brain.sh训练、03缓存、04单臂预训、05专家训练、06仿真评估。scripts/eval.py 的 run_episode 收集所有camera_image；BrainPredictor.predict产生[L, n_view, k, D]，按臂选择 latents[:, i]，ArmRunner.predict_chunk 把本地历史和 guidance set进12处adapter，policy.predict_action返回窗口；run_episode先生成所有chunk，依次提交同步 env.step({...}) 再更新，未实现网络请求或 guidance 超时复用。默认不是实时异步控制Loop证明。

details.md确证两个9维qpos与2×128视觉、128语言=402；guidance [B,4,4,896] 展平16 tokens；零初始化 out_proj。原代码 train_expert.py 的 same_stage 基于 checkpoint.unfreeze 与 args.unfreeze 一致才恢复 optimizer/adapter EMA，与论文表述B→C承继有差异。发布 ThreeRobotsStackCube 的不同 batch/选择条件另记。README称全训练数据缓存约1.5TB，Brain 4H200约1天。

# OmniFabric 官方推理实现

- **代码：** [固定提交 205c179](https://github.com/humansensinglab/OmniFabric/tree/205c17947e71bc57af2823528271617ea04ef389)，Apache-2.0。
- **权重与依赖：** [README 的下载说明](https://github.com/humansensinglab/OmniFabric/tree/205c17947e71bc57af2823528271617ea04ef389#download-model-weights)列出 OmniFabric LoRA、ChatGarment 和生成模型依赖。部分基模需接受许可后下载，代码许可不覆盖全部权重。未下载校验。
- **核对范围：** 官方 README、`scripts/run_pipeline.sh` 的逐阶段调用和输出。默认轨道视频路径使用 ComfyUI 上的 MiniMax-H3-360；论文默认方案使用 Veo 3。脚本还可选择 FLUX.2 只补背面。
- **通读：** 已完成
- **验证边界：** 静态核查源码，未安装依赖或运行推理、CLO。

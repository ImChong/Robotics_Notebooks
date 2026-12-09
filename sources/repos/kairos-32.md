# Kairos 3.2 官方代码、权重与 Kairos-Data 发布

- **项目页：** [作者技术页](https://kairos-agi.github.io/kairos32_website/)
- **论文：** [技术报告归档](../papers/kairos-32-arxiv-2612-00978.md)
- **代码：** [GitHub 固定提交](https://github.com/kairos-agi/kairos32/tree/76533f053ffa0d284df6c231f618b607c5f3b3ab)，Apache-2.0；第三方组件各自许可。
- **权重：** [14B Base](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Base/tree/b32850c86579dcf5b5d19357b7cdd6232f67817d) · [14B Generalist](https://huggingface.co/ACERobotics/Kairos3.2-WAM-14B-Generalist/tree/d676f353c87ceaa0ba53253e54267c62ca6c8fc3)，均公开列出 safetensors，模型卡 Apache-2.0。
- **数据：** [Kairos-Data](https://huggingface.co/datasets/ACERobotics/Kairos-Data/tree/76338c05c612ffac97ec9e10ef57492b64f6de8d)，2026-12-07 发布约 6.6M clips、66.9M 标注节点；其中 11.4K 小时 Ego、14.8K 小时 Robot。原始视频各按上游许可；原创指令树标注 CC BY-NC 4.0。与技术报告中 200K 小时第一人称预训练规模不同。
- **核对范围：** 根 README、数据许可表、模型下载清单、Base 开环例程、推理解码和 Agent API 接口；权重与数据只查公开元数据。
- **通读：** 已完成

## 复现入口和边界

- Base 固定样例读 32 个 LIBERO-10 窗口，用示范记录作为开环动作误差对照。Generalist 配套公开仿真闭环，另有 LeRobot 后训练入口、Torch 推理及 Jetson Thor 示例。仓库的 Agent API 需接入用户自己的机器人适配器；接口可用不等于论文 JiL 完整设置、真机训练数据和 200K 小时预训练全可复现。
- 静态核对 `examples/base_openloop_libero/run.py → KairosPolicy.predict → predict_action_chunk → pipe → decode`，解析相关 Python 源码并验证样例含 32 个各 36 步的目标窗。未下载全量数据及权重，未运行模型或真实机器人；当前环境缺少 PyTorch，官方 OmniUAS round-trip 测试未能运行。

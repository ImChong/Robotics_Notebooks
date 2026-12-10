# ZJU-OmniAI/Scene-Designer

- **代码：** [作者仓库](https://github.com/ZJU-OmniAI/Scene-Designer) · [核对快照 0b5693e](https://github.com/ZJU-OmniAI/Scene-Designer/tree/0b5693ecdc10b2096a2dcc2a113d5bbc0e51b49d)。
- **论文：** [arXiv 2610.23121v1](https://arxiv.org/abs/2610.23121v1) · [阅读档案](../papers/scene_designer_arxiv_2610_23121.md)。
- **权重与评测：** [Scene-Builder SFT 模型](https://huggingface.co/XuanyuLiu/Scene-Builder-Qwen3-VL-8B-Instruct)；[Scene-OTC-Bench](https://huggingface.co/datasets/XuanyuLiu/Scene-OTC-Bench) 是留出集，不能当训练集。
- **公开范围：** 包含 SFT、家具阶段的 Scene-GRPO、推理、批评数据与轨迹后处理；发布模型是 SFT 权重，并非论文 RL 后权重。原始采集与完整训练语料不随仓库发布。上游 SceneSmith 不内置，另行准备并遵循其许可证；未见仓库根目录主许可。
- **运行入口：** README 使用 `src.tool_server:app` 与 `src.rollout_client`；核对会话、阶段、观测、普通工具调用、家具分支比较与提交对应端点。需要模型、SceneSmith、几何服务和资产，未执行模型推理或场景生成。

## 对 wiki 的映射

- [Scene-Designer 源码时序](../../wiki/entities/paper-scene-designer.md)

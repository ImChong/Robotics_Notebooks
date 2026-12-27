# SuTaR 官方仓库、权重及运行入口

- **原文：** <https://github.com/FCCYIN/SuTaR/tree/168f1124c13c8473caa4692a8f10dc1ae5617cc5>
- **论文：** <https://arxiv.org/abs/2612.40558v1>
- **项目页：** <https://fccyin.github.io/sutar-project/>
- **代码：** <https://github.com/FCCYIN/SuTaR>
- **权重：** [SuTaR-SmolVLA](https://huggingface.co/FCCYIN/SuTaR-SmolVLA/tree/d779b8545c6869023119ed70136b28bdc6bf1b18) · [SuTaR-GR00T](https://huggingface.co/FCCYIN/SuTaR-GR00T/tree/a808cbeb1bf3532d547da29872417f7655a0eadd)
- **通读：** 已完成
- **核对范围：** 2026-12-27 固定 Git SHA；完整 README、docs/models.md、docs/reproduce.md、ATTRIBUTIONS，版本树、根许可证、训练及仿真入口脚本、公共训练设置及求解器、SmolVLA 训练封装与 AuxController、GR00T 辅助控制器和两后端部署 server、UniVTAC client/Policy；HF 仓库 API 元数据与文件列表。未下载权重、运行 GPU 训练/完整仿真或真实装置。

## 训练和部署路径

- 数据：`download_data.py`、`convert_data.py` 生成 LeRobot v2.1；SmolVLA 再通过 `prepare_data.py` 转 v3。模型准备使用 `download_models.py`（本地基座、VLM 和 T3）；GR00T 需要 Cosmos-Reason2-2B，SmolVLA 需 SmolVLM2-500M-Video-Instruct。不同 Python 环境（GR00T 3.10/SmolVLA 3.12）与独立 Isaac Sim 4.5/UniVTAC 环境。
- `scripts/train.py` 通过 `method/common/training.py` 生成 backend 原生训练命令、写配置并启动 torch.distributed.run；默认 20k 步、batch 64、seed 42、动作块 50、状态索引 0、每 5000 步发布独立推理包。GR00T 启用 tune-projector/tune-diffusion-model/tune-vlln，因此不能把方法描述为冻结整个 VLA。SmolVLA `method/smolvla/train.py:install` 给训练器安装数据处理及 AuxController；`aux.py` 记录 native forward、复用缓存及 RNG 做 trial，保留实际 gain >= 0.2 × before 且其他 mask 合法的样本，残差梯度限定适配器；`method/common/solve.py` 12 次 Adam 更新后投影并保留最优坐标。第一 batch 额外做零增量匹配检查。
- 两端运行：`scripts/serve.py` 加载对应 deployment.server；SmolVLA SeededPolicy 做 preprocess → predict_action_chunk（显式随机 generator）→ postprocess，要求有限的 50×8 action chunk；GR00T 校验 checkpoint 动作长度、模态索引和 T3 归一化，再启动 Gr00tPolicy + UniVTAC wrapper。
- `scripts/evaluate.py` 为 `scripts/eval_policy.py` 生成临时 YAML，指定 `sutar.<backend>`、qpos、指令文件；对 `put_bottle` 改名 `put_bottle_in_shelf`，独立仿真环境将 `deployment/univtac` 链到 simulator policy/sutar。每拍 `Policy.request` 只取消费的头/腕 RGB、joint、触觉 RGB 等，用 ZeroMQ REQ + msgpack（NumPy NPY，allow_pickle=False）调用 get_action；验证 chunk 为有限 N×8。Policy.action 按历史候选的 `exp(-0.01*k)` 权重累积、归一化当前动作，再 `task.take_action(..., action_type="qpos")`。server 及 client 默认 127.0.0.1:5555。该开源入口是 UniVTAC 仿真，而非 UR/Tianji 真机驱动。
- 在固定 revision 单独取出的官方脚本及其公共小模块上，实际运行 `scripts/train.py --dry-run` 两后端（输出各自 torch.distributed.run 配置），`scripts/evaluate.py --dry-run` 验证 SmolVLA Lift Bottle 与 GR00T Put Bottle 转发、映射名称及端口，`scripts/serve.py --help` 检查 CLI；退出码均 0。临时 fixture 仅用于命令解析，未执行模拟器或权重推理。

## 公开程度及许可

README 明确仅六项仿真任务分别发布 checkpoint；两家族各 6 个独立权重包，HF API 核实为公开、非 gated。SmolVLA 每个任务含 config/inference、model.safetensors、预/后处理及归一化参数、VLM assets；GR00T 每任务含 2 个 model shard 及 index、processor/statistics、T3 mini/trunk/normalization、VLM assets。SmolVLA 权重卡标 Apache-2.0；GR00T 为 NVIDIA Open Model License；根代码 Apache-2.0，LeRobot 0.6.1、Isaac-GR00T N1.7 派生代码、T3 与 UniVTAC 的上游许可和声明仍需分别核对。未发现正式真机训练示范、真机 checkpoint 或真机驱动发布。

- [论文归档](../papers/sutar-arxiv-2612-40558.md)
- [官方项目页](../sites/sutar-project.md)
- [知识节点](../../wiki/entities/paper-sutar.md)

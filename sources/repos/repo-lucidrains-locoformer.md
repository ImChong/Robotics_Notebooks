# lucidrains/locoformer：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/lucidrains/locoformer
- **入库日期：** 2026-12-10
- **核对范围：** `README.md`、`LICENSE`、`pyproject.toml`、`locoformer/locoformer.py`、`train_animal.py`、`train_enwik8.py`、`train_gym.py`、`train_microduck.py`、`train_microduck_supermimic.py`（提交 `837537a30a4bb9d846448eda77a742fe5894c372`）。
- **通读：** 已完成
- **核对的提交：** `837537a30a4bb9d846448eda77a742fe5894c372`
- **README：** https://github.com/lucidrains/locoformer/blob/837537a30a4bb9d846448eda77a742fe5894c372/README.md
- **维护方短描述：** LocoFormer - Generalist Locomotion via Long-Context Adaptation
- **文档段落：** 简介、安装与多本体使用示例、Microduck 双足 Sim2Real 复现命令、赞助与参考文献
- **核对结论：** 该仓库（v0.4.1，MIT 协议）是 Phil Wang（lucidrains）对 CoRL 2025 论文《LocoFormer: Generalist Locomotion via Long-Context Adaptation》的 PyTorch 开源实现，并扩展集成了 `SuperMimic` 世界模型与多种强化学习试验脚本。核心模块 `locoformer/locoformer.py` 提供 `StateEmbedder`、`TransformerXL`（跨试验长上下文缓存记忆）、`MemoryMLP`、`ForwardDynamics` 与主类 `Locoformer`，通过 `discrete-continuous-embed-readout` 支持多机器人不同维度状态空间与离散/连续动作空间统一切换。仓库顶层还提供 `train_microduck.py`（自动拉取 `pollen-robotics/microduck_rl` 的 MuJoCo 模型进行双足步态训练）、`train_microduck_supermimic.py`、`train_animal.py`（Humanoid/HalfCheetah）与 `train_gym.py` 等可运行脚本，依赖 `torch>=2.8` 及作者系列工具包。
- [README.md](https://github.com/lucidrains/locoformer/blob/837537a30a4bb9d846448eda77a742fe5894c372/README.md)
- [pyproject.toml](https://github.com/lucidrains/locoformer/blob/837537a30a4bb9d846448eda77a742fe5894c372/pyproject.toml)
- [locoformer/locoformer.py](https://github.com/lucidrains/locoformer/blob/837537a30a4bb9d846448eda77a742fe5894c372/locoformer/locoformer.py)
- [train_microduck.py](https://github.com/lucidrains/locoformer/blob/837537a30a4bb9d846448eda77a742fe5894c372/train_microduck.py)

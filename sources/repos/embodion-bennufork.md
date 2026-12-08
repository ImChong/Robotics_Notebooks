# Embodion/BennuFork｜评测适配器与冻结技能源码

- **类型：** repo
- **代码：** <https://github.com/Embodion/BennuFork>
- **固定提交：** [3b8125ea7c4e8ec33d490043f9630993d08a7e1e](https://github.com/Embodion/BennuFork/tree/3b8125ea7c4e8ec33d490043f9630993d08a7e1e)
- **核对范围：** 根 README、评测适配器 README/SUBMISSION、`deploy.py`、`model.py`、`selector.py`、`skill_proc.py`、`skill_worker.py` 与本地感知资源入口。未运行控制器、仿真、权重下载或实机。
- **通读：** 已完成
- **开放边界：** 公开的是冻结技能与评测适配器，不是完整的 147 次智能体开发会话；根目录未见统一许可证，依赖及子目录按各自文件核对。部分感知权重须另下。
- **论文：** [BennuFork 论文](../papers/bennufork-2612.07080.md)

入口在 `policy/BennuFork/`。首帧和指令决定技能，后续观测经隔离 worker 进入同一技能直到 reset；无法选择时走 HoldSkill。评测时不调用 LLM/VLM，不等于不用视觉模型。

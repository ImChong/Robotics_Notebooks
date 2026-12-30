# Omni-Agent 官方代码与运行核对

- **仓库：** [Omni-Verses/Omni-Agent 固定版本](https://github.com/Omni-Verses/Omni-Agent/tree/af231250b073917ac1e1e6a3d8a660e0e103fd29)
- **项目：** https://omni-verses.github.io/Omni-Agent/
- **论文：** https://arxiv.org/abs/2612.35524
- **许可：** MIT；第三方专家另有许可。PyPI [omni-agent-harness 0.3.0](https://pypi.org/project/omni-agent-harness/0.3.0/) wheel 194920 B，sdist 203855 B。
- **核对范围：** README、pyproject、architecture、mind、bench、数据卡与许可证；固定版本核心 Python、preset、任务真值和清单、选定单测。未下载全部网页媒体、模型、输入归档。
- **通读：** 已完成

CLI entry point `omni_agent.cli:main`、Python `Agent.ask`，`app.build` 从 preset 构建 Kernel 并启动插件，`LoopPlugin.run_turn` 驱动。Sense 通过 turn.start 生成卡片，`sense/engine.py` 维护句柄，tool.before 检查，request.before 管理图像窗口；`mind/crosscheck.py` 捕获输入、启动两个副轨迹，比较 JSON 后必要时运行 judge，向主轨迹交还一次裁决提示。比较异常可能落为空分歧。运行记录 result.json、events.jsonl、replicas.json、gate.json。MCP `sense_open` 等工具不替代调用方循环，完整 Mind 需 `omni_ask`。

独立验证：66 个 Python AST 通过；选定 kernel/types/app/bench/e2e 原始测试 62 pass、2 skip、1 deselected（共享运行目录多进程测试），生成原样例 CSV、WAV 与 MP4 后使用 fake LLM；不是实际大模型调用。238 份任务真值统计与 HF 清单对账，见数据归档。无 GPU/真实模型/机器人实测。依赖 Python ≥3.10、OpenAI SDK、PyYAML、NumPy、SciPy、matplotlib、Pillow；可选 perception、MCP、重型专家 torch/transformers/SpeechBrain；ffmpeg 与 OCR 运行依赖按需安装。

[知识页](../../wiki/entities/paper-omni-agent.md)

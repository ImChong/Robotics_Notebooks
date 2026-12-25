# LeRobot 官方文档与 rollout 入口复核

- **类型：** Hugging Face 官方文档 / 源码
- **文档：** <https://huggingface.co/docs/lerobot/index>、<https://huggingface.co/docs/lerobot/lerobot-dataset-v3>、<https://huggingface.co/docs/lerobot/inference>
- **代码：** <https://github.com/huggingface/lerobot>
- **版本：** 2026-12-25 官方在线页面快照（动态 main 文档，非特定 PyPI release）；数据格式为 v3.0。
- **核对范围：** 官方入口完整正文（采集→记录→训练→部署、无硬件仿真入口、数据可视化），v3.0 数据集文档中的流式训练/subfolder/图像增强章节，Policy Deployment 的策略定义、dispatch/hold 交接、程序接口及 cadence 参数章节；官方主分支 `src/lerobot/scripts/lerobot_rollout.py` 入口（blob 49a419e191f8ed5113ab651f29f4b7125c0ab6ff），未通读整个 API 参考、所有模型及硬件驱动，也未执行 CLI 或真机。
- **通读：** 已完成
- **许可证：** Apache-2.0（代码；Hub 模型/数据集条款单独核对）

## 证据摘要

- 数据集v3.0以状态/动作时间戳与同步视频为接口，分片、offset、统计与任务描述集中在 metadata；支持流式训练，无须先完整下载视频。
- `lerobot-rollout` 入口根据配置建立 context，创建并 setup strategy，随后进入交互式 session 或 strategy.run，finally 负责 teardown；terminal fault 返回非零。当前支持 Base、Sentry、Highlight、DAgger、Episodic 与扩展策略。
- `fps` 默认 30，`interpolation_multiplier` 默认 1，可增大机器人命令频率；实际时延、饥饿、超预算在 cadence 日志核验。异步 dispatch 需检查运动许可和 hold 握手，软件 hold 不保证物理静止或维持夹持。
- Sentry 持续录制可自动上传，Highlight 保存环形缓冲，DAgger 可仅录纠正窗口或连续录制，Episodic 显式重置阶段。未授权上传或启动任何硬件。

## 对 wiki 的映射

- [LeRobot](../../wiki/entities/lerobot.md)

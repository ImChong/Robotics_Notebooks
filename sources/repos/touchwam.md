# TouchWAM 开源实现与发布资产

- **代码：** [PhanesAI/TouchWAM](https://github.com/PhanesAI/TouchWAM) · [固定版本 eda9ee6](https://github.com/PhanesAI/TouchWAM/tree/eda9ee6ad61f0fa2c826a9698b379dad883d8115)
- **许可：** 代码 Apache-2.0；第三方依赖、权重和公开数据按各自发布条款。
- **权重：** [官方集合](https://huggingface.co/collections/PHANES-AI/touchwam-models-6b14d2541caa2fabe363554b) 的 API 列出 Pretrain、DexJoCo-VA、HandsOn、UniVTAC 四个模型仓；UniVTAC 仓包含多个按任务权重。清单不能推出论文所有真机与反射组件均可直接复现。
- **数据：** [官方集合](https://huggingface.co/collections/PHANES-AI/touchwam-datasets-6b14d259033bd05fdde3c6ca) 的 API 列出 10 个子集；README 报告首批约 1,106 小时，非论文全量 8,048 小时。各数据卡保留上游许可；不把全部数据归到同一许可证。
- **核对范围：** README 发布矩阵、HF 两个集合 API、部署 launcher、WebSocket server、policy 与同步 executor；未下载模型和大数据、未运行 GPU 或真机。
- **通读：** 已完成

## 公开实现边界

- `scripts/deploy.py` 委托 `touchwam.serving.server.main`。`PolicyServer.predict` 验证请求和动作契约，拆解触觉字段（适用时），调用 `TouchWAMPolicy.predict`。
- 同步执行器消耗缓冲动作，缓冲用尽才调推理引擎生成新块；policy 按契约回报模型表示或绝对动作，并返回动作块 ID、偏移和契约摘要。没有要求同一客户端把增量再叠加一次。
- 基础模型使用 `eef_base_delta`；RW-RL、DROID 和 RoboCOIN phase1 的发布快照不能直接当作相同动作定义继续训练。推理的内部计时不能替代传感器到执行器端到端时延。

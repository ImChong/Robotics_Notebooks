# RoboLiveMem 官方实现核对

- **仓库：** [RoboLiveMem/RoboLiveMem @ 7c5f2e3](https://github.com/RoboLiveMem/RoboLiveMem/tree/7c5f2e3d5e6ba073b4e574df7746ae1ef9603fd7)。
- **许可证：** 代码为 [MIT](https://github.com/RoboLiveMem/RoboLiveMem/blob/7c5f2e3d5e6ba073b4e574df7746ae1ef9603fd7/LICENSE)。不替第三方资产、场景与模拟器重新授权。
- **已核对：** README、PROTOCOL.md、robolivemem/__main__.py、serve.py、eval.py。二维 tabletop 是不依赖 GPU/模拟器/API key 的协议小样，三层模拟服务器与执行前复核入口已列于发布清单。写逐回合 JSONL，可以恢复已完成的任务/种子/条件。
- **未开放：** README 将论文的逐回合结果、日志、视频标为待发布；模拟器层新鲜/陈旧帧、离线问答、失败分类分析脚本也未开放。真实感层需另装 BEHAVIOR-1K 与其资产。源码审阅，不声称跑过作者程序或模型。

# MiniSkydive 官方仓库

- **链接：** https://github.com/MiG-NJU/MiniSkydive/tree/6b1879aba6bfd1e5c805eb148313190ae6629417
- **许可：** Apache-2.0；版本0.2.1，macOS完整原生体验，Windows/Linux/Android预览。
- **核对范围：** README、pyproject.toml、核心 runtime、memory、history_store、types、parser 和 local API security；官方项目包含 Skydive-Arena、MCP/Skill。
- **通读：** 已完成

实际当前应用默认SenseVoice-Small int8本地ASR，兼容HTTP VLM及原生Realtime/Gemini Live连接；不同于论文Qwen3-ASR-1.7B基准。runtime的submit_partial_speech、stop_current与_run_goal管理流式事件和取消；当前代码可有快捷即时执行分支，不能认为所有应用路径等同无词汇规则的论文评测。真实共享上下文默认128K可按服务限制收缩，而论文OmniInteract单独16轮。历史默认4000图/1GiB保留，最低64图，超限低水位85%；因此原图并非无限无损保留。服务默认本机8790、无登录认证；跨站防护不等于网络服务身份授权。

尝试原测试失败：当前环境无pytest。独立原始类合成内存/历史三断言通过（截断到8张、日志仍11条、短窗口前缀保持）；没有连接真实账户、屏幕、麦克风、远程模型或实际执行桌面操作。

[知识页](../../wiki/entities/paper-miniskydive.md)

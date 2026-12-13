# FAST-Evolve 官方实现

> 来源归档（repo）

- **链接：** [GitHub](https://github.com/openJiuwen-ai/FAST-Evolve) · [AtomGit](https://atomgit.com/openJiuwen/FAST-Evolve)
- **核查提交：** [8a5842bd6ba5255a684a8dd3fa7f9f6a814d14ba](https://github.com/openJiuwen-ai/FAST-Evolve/tree/8a5842bd6ba5255a684a8dd3fa7f9f6a814d14ba)（以 GitHub 为准，未比较镜像提交）
- **许可证：** Apache-2.0（仓库 LICENSE）
- **项目页：** <https://evotrias.github.io/>
- **论文：** <https://arxiv.org/abs/2611.15309v2>
- **对 wiki 的映射：** [EvoTrias](../../wiki/entities/paper-evotrias.md)
- **核查日期：** 2026-12-13。

## 静态源码核对

- README 使用 Circle Packing 作为入口；需要 Python 3.11+、宿主编码智能体和单独配置的模型服务。仓库不提供内置模型。
- `evo_trias/evotrias/mcp/public_tools.py` 把已完成尝试的验证结果引用交给控制器；满足条件的结果进入成功池，供后续选择。
- `evo_trias/evotrias/hooks/claude/scheduler_hooks.py` 在执行者退出时查询尝试记录，据此标记任务完成或失败。
- 只做静态核对，未安装插件、连接模型或执行优化。

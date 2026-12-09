# sim-plugin-starccm

- **类型：** GitHub 中可独立安装的求解器插件
- **官方源码：** <https://github.com/svd-ai-lab/sim-cli/tree/7f43742a6f59bece1dee046700c4b040db3e024b/plugins/starccm>
- **核验日期：** 2026-12-09
- **许可证：** Apache-2.0
- **通读：** 已完成
- **核对范围：** 通读当前插件 README、许可说明和兼容性矩阵，核对 pyproject.toml、驱动发现、CLI 的 run、runner.execute_script 和 StarccmDriver.run_file。
- **历史入口：** <https://github.com/svd-ai-lab/sim-plugin-starccm>。2026-10-07 的归档记录为公开，此轮原仓和 raw README 均不可获取。
- **知识节点：** [sim-plugin-starccm](../../wiki/entities/svd-ai-lab-sim-plugin-starccm.md)

## 现行发布与运行

原独立仓已无法读取。维护方在 sim-cli 主仓的 plugins/starccm 子目录提供了同名可独立安装包，README、包元数据和 StarccmDriver 一致指向 Java 宏的单次批处理入口。

- 插件版本为 0.1.0，依赖 sim-cli-core 0.3 或更新版本。包注册 `sim.drivers`、`sim.skills` 和 `sim.plugins` 三组入口。
- `sim run --solver starccm path/to/macro.java` 根据求解器名加载驱动。`execute_script()` 采集工作区变化，并交给 `StarccmDriver.run_file()` 调用主机的 `starccm+ -batch`。
- 驱动返回退出码和标准输出、错误输出。CLI 尝试从输出末尾解析结构化 JSON，写入运行历史和原始日志。插件兼容性配置列出 21.02/2602，主机需单独安装并授权 STAR-CCM+。

## 参考资料

- [插件 README](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/plugins/starccm/README.md)
- [包元数据](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/plugins/starccm/pyproject.toml)
- [驱动发现](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/src/sim/drivers/__init__.py)
- [CLI](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/src/sim/cli.py) 与 [执行器](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/src/sim/runner.py)
- [STAR-CCM+ 批处理驱动](https://github.com/svd-ai-lab/sim-cli/blob/7f43742a6f59bece1dee046700c4b040db3e024b/plugins/starccm/src/sim_plugin_starccm/driver.py)
- [最初的策展文章](../blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)

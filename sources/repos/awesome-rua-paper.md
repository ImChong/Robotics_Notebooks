# Awesome RUA Papers

- **原始链接：** <https://github.com/mikamikasuki/awesome-rua-paper>
- **上游官网与 README 所列仓库：** <https://github.com/ztxtech/awesome-rua-paper>
- **项目页：** <https://ztxtech.github.io/awesome-rua-paper/>
- **核对版本：** [0219383](https://github.com/mikamikasuki/awesome-rua-paper/tree/02193832d4544dfa6a1b1805afb818482b430286)（2026-12-23；2026-12-29 核对；两个 GitHub 入口的 HEAD 实测相同）
- **核对范围：** README 数据入口与生成目录、官方 DATA_MODEL、CURATION、MAINTAINING、AUTOMATION、BOT、THIRD_PARTY、CLI/build/store/heat/site 相关源码、许可；完整 141 条 YAML 由 CLI 校验，并从原始记录重新构建 SQLite 与导出。非 141 个外链工作逐篇核读。
- **通读：** 已完成
- **许可证：** 仓库 [MIT](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/LICENSE) 源码，[CC0-1.0](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/LICENSES/CC0-1.0.txt) 策展数据与文档；第三方材料另有权利约束。
- **主要源码：** [cli.py](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/src/rua_awesome/cli.py)、[build.py](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/src/rua_awesome/build.py)、[store.py](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/src/rua_awesome/store.py)、[heat.py](https://github.com/mikamikasuki/awesome-rua-paper/blob/02193832d4544dfa6a1b1805afb818482b430286/src/rua_awesome/heat.py)。
- **本地复核：** 在隔离 checkout 运行 `python -m rua_awesome validate`：141 条通过；`python -m rua_awesome build` 成功，按来源 55 journal / 35 conference / 27 blog / 16 social / 8 video；`query --source journal --search robot-use --limit 2 --json` 成功返回两条记录（Smoke Before Fire 与 Bayesian-RUA）；`python -m pytest -q` 官方离线测试 210 项全部通过；SQLite integrity_check 返回 ok，独立查询验证热度示例 10 次引用、100 stars 得 6.5/warm。未执行实时爬取、发布、外部模型或机器人实验。
- [项目页核对记录](../sites/awesome-rua-paper.md)
- [对应详情](../../wiki/entities/awesome-rua-paper.md)

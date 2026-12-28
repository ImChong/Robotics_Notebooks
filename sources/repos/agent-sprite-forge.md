# Agent Sprite Forge (ASF)

- **原文：** [仓库](https://github.com/0x0funky/agent-sprite-forge) · [固定提交](https://github.com/0x0funky/agent-sprite-forge/tree/6b4e565a14712af701d94acd13cdbbeb1633d14a) · [中文 README](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/README.zh-CN.md)。
- **版本与维护者：** v1.1.2（2026-12-28；固定 Git SHA 6b4e565a14712af701d94acd13cdbbeb1633d14a），0x0funky；manifest 确认版本与 MIT 许可。
- **代码：** [GitHub](https://github.com/0x0funky/agent-sprite-forge)。
- **核对范围：** 英文/简中 README 全文、简中 docs/zh-CN/more.md、五个 SKILL.md 的能力与入口、docs/tools.md、routes-and-keys.md、which-ai.md、moves-things-directions.md、sprite-sets.md、maps.md、pixel-styles.md、playable-games.md、validation-2026-12-27.md、known-limitations.md；README/文档的配图以图注与文字为准，未量测展示视频；核读最新版本 CHANGELOG、LICENSE、THIRD_PARTY_NOTICES、manifest、核心路由（resolve/generate）、母图 run_takes、map_nav 的 check_bundle、输出契约与原仓测试。未声称阅读全部其他语言翻译、历史 CHANGELOG 或每行源程序。
- **通读：** 已完成

## 原文核对摘要

1. **实际功能：** 五个 Agent Skills 是媒体生成路由和本地处理工具的组合，不包含专用生成式基础模型权重。API 依赖外部凭证；本地 CLI 使用已登录账号配额，不代表免费；代码绘画不需要媒体模型但必须标记来源。默认无开销上限。
2. **v1.1.2：** [作者对照](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/docs/which-ai.md) 为每组一次、同角色双动作测试，四个路线耗时 13/22/101/65 min。v1.1 的关键帧方法、32 视图及八方向不是普适物理重建。合成图像、模型动作、实际游戏脚本与引擎导出须分开。
3. **运行条件、测试和限制：** [工具](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/docs/tools.md) · [2026-12-27 实际试验记录](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/docs/validation-2026-12-27.md) · [已知限制](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/docs/known-limitations.md)。作者在 Windows Chrome/Edge、部分 Godot 无窗口加载验证；真实手机未测、渲染游戏页面不是完整 Godot/Unity 工程。图形 QA 不能自动证明人体结构、动作或美感。
4. **独立验证：** 原仓 Linux 离线 pytest 使用隔离 HOME、无真实 API key 执行 `tests/test_route_media.py tests/test_codeart2d_pixelspec.py tests/test_map_nav.py tests/test_export_godot.py tests/test_install_skills.py -m 'not perf and not bench'`，152 passed、1 deselected。模拟路由并不证明付费服务调用；PixelSpec、导航、导出、安装测试为本地执行，未调用媒体模型、安装用户技能、访问用户账户或运行真实游戏。
5. **许可：** [LICENSE](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/LICENSE) MIT；[第三方声明](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/THIRD_PARTY_NOTICES.md) 指明 pixelfx 外部依赖、保留 CREDITS 和来源，生成媒体不由本库 MIT 自动授权。

- **对 wiki 的映射：** [Agent Sprite Forge](../../wiki/entities/agent-sprite-forge.md)。

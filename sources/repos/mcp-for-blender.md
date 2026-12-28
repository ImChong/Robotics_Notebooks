# MCP for Blender：Blender 双向工具桥

- **类型：** 开源工具仓库
- **项目页：** <https://mcp-for-blender.com/>
- **作者/维护者：** Siddharth Ahuja（非 Blender 基金会官方）
- **版本与许可：** 2.7.0；GPL-3.0-or-later，2.3.4 及此前 MIT
- **核验日期：** 2026-12-28
- **核对范围：** 固定提交 README 安装、客户端、能力、协议、安全、遥测、许可和第三方提供者章节，TERMS_AND_CONDITIONS 全文、官网、pyproject.toml、server.py send_command/execute_blender_code/main 与 addon.py socket/queue 主线程入口、LICENSE；未逐读所有生成服务实现或外链视频，未启动 Blender。
- **通读：** 已完成
- **知识节点：** [MCP for Blender：Blender 双向工具桥](../../wiki/entities/mcp-for-blender.md)

## 一手资料

- [固定源码或官方 MCP 文档](https://github.com/ahujasid/mcp-for-blender/tree/ed60f22a78d1a30e57178622092dcb6bda0fa9e6)
- [README](https://github.com/ahujasid/mcp-for-blender/blob/ed60f22a78d1a30e57178622092dcb6bda0fa9e6/README.md) · [许可证](https://github.com/ahujasid/mcp-for-blender/blob/ed60f22a78d1a30e57178622092dcb6bda0fa9e6/LICENSE)

## 技术与核验

Python >=3.10、Blender >=3.0。客户端启动 FastMCP stdio server，连接默认 localhost:9876 的 addon JSON/TCP。send_command 持锁串行化请求响应；addon socket thread 缓存 UTF-8 数据并入 command_queue，主线程 timer drain 调度 bpy。execute_blender_code、get_scene_info、look 构成编辑观察闭环；可选资产导入、外部生成与云渲染并非全本地。

命令行配置、安全模式、拆分 UTF-8 socket 回归三组原仓测试实际 97 passed（纯 Python/模拟，不需 Blender GUI）。未运行真实 Blender 场景、生成或渲染 API。源码 start 在 bpy.app.background 拒绝启动，普通 blender -b 不可直接当作服务。

## 使用与边界

安装 uv，按官方说明配置 uvx mcp-for-blender 并安装/启用 addon；原 PyPI 名 blender-mcp 兼容，新配置用新名。保持 loopback，空白工程查看摘要、多角度 look，再分步编辑并保存版本。

TCP 无认证与加密，不应暴露公网。BLENDER_MCP_SAFE_MODE=1 为可选 AST 检查而非 OS 沙箱。默认最小遥测，内容采集需 opt-in；DISABLE_TELEMETRY=true 可完全关闭。外部生成/渲染可能收费；导出机器人资产需另验单位、碰撞、惯量和许可证。

# Unity Codex Astra Games（akhilm2223/unity-codex-astra-games）

- **类型：** 独立开源 Unity 6 编程 Agent 技能与 C# 工具包
- **仓库：** <https://github.com/akhilm2223/unity-codex-astra-games>
- **作者：** Akhil Mattaparthi（GitHub 个人资料与 README）
- **版本：** [d72e5d21433dff34999c459a5c587ad999ce5364](https://github.com/akhilm2223/unity-codex-astra-games/tree/d72e5d21433dff34999c459a5c587ad999ce5364)，2026-12-19，plugin.json 0.3.0
- **许可证：** MIT（第三方引擎、MCP、游戏资产与模型服务各自适用独立许可）
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** 固定 Git commit 的 README、GAME.md、CONTRIBUTING、LICENSE、全部五份 docs 指南、12 份 SKILL.md、10 份 director reference、regression field guide、4 份 C#（共 622 行）、两个 JSON manifest 与 AGENTS.md/config.toml 模板；核查 41 个受版本控制文件的文件树。官方 Sportacle 首页 HTML 和 GitHub 作者个人资料已核对；未进入摄像头游戏、未观看所有外链视频、未逐读第三方参考文献、未安装或执行 Unity/Codex/MCP。
- **知识节点：** [Unity Codex Astra Games](../../wiki/entities/unity-codex-astra-games.md)

## 一手入口

- [README 与安装路线](https://github.com/akhilm2223/unity-codex-astra-games/blob/d72e5d21433dff34999c459a5c587ad999ce5364/README.md)、[12 技能](https://github.com/akhilm2223/unity-codex-astra-games/tree/d72e5d21433dff34999c459a5c587ad999ce5364/skills)、[连接手册](https://github.com/akhilm2223/unity-codex-astra-games/blob/d72e5d21433dff34999c459a5c587ad999ce5364/docs/01-connect-codex-to-unity.md)、[GAME.md](https://github.com/akhilm2223/unity-codex-astra-games/blob/d72e5d21433dff34999c459a5c587ad999ce5364/GAME.md)。
- [第三方 Coplay MCP for Unity](https://github.com/CoplayDev/unity-mcp) — 实际编辑器桥接依赖，不是本仓重新实现的 MCP server。
- [作者 GitHub](https://github.com/akhilm2223)、[Sportacle 官网](https://livewebtennis.com/) — 作者介绍与公开网页游戏入口。该日作者 bio 自报 80,000+ 玩家、Rutgers CS junior、med tech ML systems；非独立统计。未找到可确认近十万或 Astra Games 提交的一手记录；游戏原始代码不在当前仓库。
- [Garry Tan gstack](https://github.com/garrytan/gstack) — README 明确称技能仓库形式受其启发。

## 源码证据

- `PlaytestProbe.cs` 使用 unscaledDeltaTime 记录帧间隔；长序列丢弃前30个样本后排序计算平均帧时对应 FPS 和 p95；记录错误/异常/assert、最多5条错误、截图文件名；CLI standalone 退出；不提供输入自动化、任务成功判断、CPU/GPU 分解或 p99。不可用生成的报告替代打开截图及实际输入验证。
- `FeelKit.cs` 的 Impact 在速度阈值8以上按平滑后的帧长乘0.9及权重、限幅8–24ms做实时等待；相机随机位移平方衰减；SlowRoutine 用 unscaledDeltaTime 和 smoothstep 回升，fixedDeltaTime 同步缩放；代码用 MonoBehaviour 公开字段而非 Skill 推荐的 ScriptableObject。
- `BuildAll.cs` 面向 Windows/Web/Android/macOS，取启用的 EditorBuildSettings scenes，检查模块并调用 BuildPipeline.BuildPlayer；批处理出口0/1/2；无独立 iOS 构建入口。
- `AssetIntake.cs` 读取本地已下载 package 的 gzip/tar pathname；拒绝默认覆盖 ProjectSettings 或 Packages/manifest，已有 Assets 文件冲突仅告警；事件及 SessionState/快照恢复，idle+有新增文件是回退判定，并非完整事务校验；可报告与转换部分 Built-in shader 到 URP/Lit，不自动购买/下载，不保证自定义 shader、覆盖更新或全部资产安全。
- 作者 README 自报 Unity 6000.7.0f1 Windows 构建四工具零错误零告警与 probe 输出；仓库没有完整 Unity 工程、自动化 CI 测试、游戏源码、资产或独立多端结果，本次静态核验不能当作重新编译或实际游玩。

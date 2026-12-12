# HKUDS Game-Anything：固定仓库与官方站核对

- **类型：** 官方仓库与项目站
- **组织：** HKUDS
- **项目：** <https://agx.cool/>
- **代码：** <https://github.com/HKUDS/Game-Anything>
- **固定提交：** `3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc`
- **许可：** [MIT](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/LICENSE)；另见 [第三方声明](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/THIRD_PARTY_NOTICES.md)
- **核对范围：** 固定 README 的制作流程、GameHub/AGX、AI Practice、训练协议与许可；源码静态追踪 Big-O Warehouse 的浏览器输入、共用内核、规则回报及无界面环境。
- **通读：** 已完成

## 一手资料

- [固定 README](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/README.md) · [框架说明](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/harness/README.md) · [环境协议](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/harness/kits/schemas/game-api.md)
- [CLI 分流](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/harness/cli/ga.mjs) · [环境命令](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/harness/cli/lib/commands-env.mjs) · [无界面装载器](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/harness/cli/lib/env.mjs) · [环境运行时](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/harness/agent-api/js/env-runtime.mjs)
- Big-O Warehouse：[清单](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/games/sorter/ga.json) · [网页入口](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/games/sorter/game/index.html) · [浏览器交互](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/games/sorter/game/main.js) · [共用内核](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/games/sorter/game/ga-kernel.js) · [游戏规则](https://github.com/HKUDS/Game-Anything/blob/3ea5ffcea0e3a1b1c567d452efad6d3ba6def7cc/games/sorter/game/rules.js)

## 核对摘记

- 浏览器脚本先注册 GAKernel 与 GAME_RULES，再由 main.js 以动作 ID 调用内核；不是自然语言控制真机。
- 无界面进程装载同一游戏内核与规则，按声明的划分重置种子及难度。终局 success 与积分、电量分开，状态观察与合法动作独立提供。
- 16 是官方 README 的首发目录规模。市场任务学习曲线不等于 16 项总体成绩。官方站静态访问只确认公开入口，在线赛局与第三方服务未验证。
- 本次未安装依赖、运行游戏、复跑策略训练或提交游戏。

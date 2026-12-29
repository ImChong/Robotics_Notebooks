# Bloodshot · Anomaly 代码式电影工作室

- **类型：** repo
- **原文：** [官方仓库](https://github.com/anomalyco/bloodshot) · [固定版本 46eed9c](https://github.com/anomalyco/bloodshot/tree/46eed9c0a48bceb3b19e3b70a30720e9b6d99d0b)
- **版本：** 2026-12-29 dev commit；README 标注 Bloodshot 0.1.0、目标 Blood 0.0.23，1.0 之前不保证向后兼容。Blood 包快照固定 f3fc22cb0beab5bef698feaf274a7d472deb61af。
- **正式发布：** [stable manifest](https://anoma.ly/release/bloodshot/cli/stable.json) 为 0.1.1，2026-12-26，macOS arm64 6,846,324 B 与 Linux x64 10,185,789 B tar.gz；本次下载 Linux 压缩包并核对清单大小和 SHA-256（81e318b5fcd81b150e132d4a982801979933cabb27cb2b17d537fe5045decb1f）一致，存在 binary/LICENSE/THIRD-PARTY-NOTICES；未核验签名或执行该二进制。
- **核对范围：** 官方 README、ARCHITECTURE、setup、Bloodshot SKILL、first-film、LICENSE、THIRD-PARTY-NOTICES 中相关组件、workspace、工具链固定值、scripts/bloodshot、lib/build、Celadon 示例、stage/eval、CLI/verify_scene 与包 DAG 的核心实现及对应入口。未安装 Blood 编译器、未运行渲染或合成媒体。
- **通读：** 已完成
- **许可证：** MIT（Anomaly），字体 SIL OFL 1.1，部分着色表 Apache-2.0、第三方资产及媒体库另有许可。
- **文档：** [架构](https://github.com/anomalyco/bloodshot/blob/46eed9c0a48bceb3b19e3b70a30720e9b6d99d0b/ARCHITECTURE.md) · [环境](https://github.com/anomalyco/bloodshot/blob/46eed9c0a48bceb3b19e3b70a30720e9b6d99d0b/docs/setup.md) · [Agent Skill](https://github.com/anomalyco/bloodshot/blob/46eed9c0a48bceb3b19e3b70a30720e9b6d99d0b/skills/bloodshot/SKILL.md)
- **映射：** [Bloodshot 详情](../../wiki/entities/bloodshot.md) · [视频生成与编辑流程](../../wiki/methods/video-generation-workflow.md)

## 核心原理与入口

- 一个 `.blood` 电影场景由纳秒时钟驱动；编译时分为 core、scene、verify、host、leaf 五批，前向依赖。资产与因果仿真可先准备/录制，绘制由绝对时间采样。
- 源码构建 `scripts/bloodshot` → `scripts/lib/build.sh` 的 `compile_example/build_if_needed` → 固定 Blood 工具链 → `target/<example>`。Celadon 的 `main` → `run` → `run_parametric_cli` → `film` 和 `Painter.draw`。
- `src/host/commands/cli.blood` 的 `run_scene_cli` 路由 CPU 验证、单帧/多帧、视频；`src/stage/eval.blood` 的 `eval_scene_frame_into` 计算当前时间状态，host 负责 native render 和编码；`src/host/capture/verify_scene.blood` 提供预渲染验证门禁。
- `SceneReader` 可重复/逆序选帧，`tools/rolls.blood` 在锁定二进制、资产和采样配置下拼接半开区间，proof 对同后端同输入验证哈希。跨硬件/驱动像素相同不可仅据文档推定。
- 公开环境：macOS arm64/MetalRT，Linux x86_64 headless CPU 或 WGSL，Windows x64 源码实验支持；Linux 额外 FFmpeg 8+、C23 编译器、wgpu-native 29.0.1.1 与字体/媒体依赖。独立 CLI 安装入口以 README 和发布清单为准。

局部核验：固定源码脚本 launcher、build.sh、render.sh、install-toolchain.sh 的 bash -n 通过；清单及 Linux 压缩包 SHA-256 匹配。未运行 Blood 编译及渲染。

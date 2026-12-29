---
type: entity
project_id: bloodshot
project: https://github.com/anomalyco/bloodshot
code: https://github.com/anomalyco/bloodshot
tags: [video-production, 3d-graphics, agent-skills, open-source]
status: complete
updated: 2026-12-29
summary: "Blood 原生代码式影视工作室，以绝对时间求值画面，结合程序化建模、光线追踪、合成及可执行的逐帧验证。"
original:
  - ../../sources/repos/bloodshot.md
sources:
  - ../../sources/repos/bloodshot.md
related:
  - ../methods/video-generation-workflow.md
  - ../methods/agent-skill-packaging.md
  - ./remotion.md
---

# Bloodshot：代码式原生电影工作室

## 一句话定义

将电影的镜头、程序化几何、材质、编辑和后处理写成 Blood 程序，编译后以纳秒时钟求值并渲染画面，可用 Agent 修改和验证源码而不依赖多个 GUI 应用。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| CLI | Command-Line Interface | 命令行入口 |
| PBR | Physically Based Rendering | 基于物理的材质渲染 |
| SDF | Signed Distance Field | 有符号距离场 |
| QA | Quality Assurance | 画面及输出质量检查 |
| FFI | Foreign Function Interface | 调用各平台原生宿主 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 团队 | Anomaly（anomalyco） |
| 版本 | README 仍标注 0.1.0；官方 stable 清单实际为 0.1.1（12 月 26 日），固定 dev [46eed9c](https://github.com/anomalyco/bloodshot/tree/46eed9c0a48bceb3b19e3b70a30720e9b6d99d0b)，Blood 0.0.23 |
| 许可证 | MIT；第三方字体、资产、编码库按各自许可 |
| 定位 | 代码式影片、程序化三维可视化和创作技能；不是面向机器人控制的物理仿真 benchmark |

用于机器人论文讲解、算法示意和产品短片时，源代码与镜头参数能追溯并可复用；演示画面与真实控制日志、物理验证仍应严格区分。

## 核心机制

1. **时间作为源真值。** Scene 在绝对纳秒 `t_ns` 处求值；构建时准备几何和素材，Painter.draw 读取 Sample。因果仿真仍需依序推进或预录制，不能因可随机读帧就推断所有动力学求解器无历史。
2. **程序化场景。** 支持旋转体、扫掠、SDF、glTF/GLB、OpenPBR 材质、相机光圈/快门与路径追踪；还有二维文字、层合成、时间轴及编辑导出。原生 FFI 将绘制与不同平台宿主隔离。
3. **验证先于出片。** `verify` CPU 检查布局溢出、跳变、对比度、GPU 容量和可选音频门限；`catalog` 查 API，`scout` 查构图，`--set` 改类型化参数，`--still/--stills` 看单帧，最后渲染并 QA。验证通过不等于画面审美、几何或物理正确。
4. **独立选帧与分布式。** `SceneReader` 允许重复和逆序读取，分片工具按半开帧区间工作，锁定资产、程序、后端、采样与时钟，通过哈希、时间戳与区间连续性验收；不外推跨硬件逐像素一致。

```mermaid
flowchart LR
  A["影片源码与固定资产"] --> B["Blood 编译与 Scene"]
  B --> C["按绝对时间采样"]
  C --> V["CPU 逐帧验证"]
  C --> R["场景布局与原生渲染"]
  V --> R
  R --> M["后处理与帧导出"]
  M --> Q["编码与 QA"]
  Q --> A
```

## 工程实践

| 场景 | 官方入口 |
|---|---|
| 源码构建 | `scripts/bloodshot setup` 配置固定 Blood 工具链；`build celadon` 编译例子 |
| 快速验证 | `scripts/bloodshot verify celadon`、`scout celadon`、`params celadon` |
| 只看画面 | 原生 `target/celadon --still target/cup.png --at f57`；示例时长 2 秒、60 FPS，共 120 帧，不需音频 |
| 输出与评测 | `--stills` 选帧比较，`render` 导出；`proof` 固定设置、校验全图哈希 |
| Agent | [官方技能及分层参考文件](https://github.com/anomalyco/bloodshot/tree/46eed9c0a48bceb3b19e3b70a30720e9b6d99d0b/skills/bloodshot)，供编码 Agent 查询实际 API、检查画面与导出 |

官方下载 stable 0.1.1 Linux x64 压缩包 10,185,789 B，本次大小及 SHA-256 与清单一致；未核验签名或执行。项目宣称每影片可编译约 5 MB 原生二进制，不能与整个 CLI 压缩包大小直接比较；Linux/Windows 仍需要系统媒体、字体和 GPU 运行库，不能视作完全无依赖的可移植文件。MetalRT 为 Apple Silicon，Linux 默认 WGSL 计算路径遇到不支持的场景特性会回退 CPU，显式选 WGSL 则报错；作者 GPU 性能目标不代表 RTX 3070 笔记本的实测表现。

## 源码运行时序图

以下以实际 Celadon 视觉示例入口和 CLI 为依据；不将影片创作流程概括成生成模型推理。

```mermaid
sequenceDiagram
  participant U as 使用者或 Agent
  participant B as scripts/bloodshot 和 lib/build.sh
  participant F as Celadon main 与 run_parametric_cli
  participant E as eval_scene_frame_into 和 Painter.draw
  participant V as verify_scene.blood
  participant H as Native Host 与 Encoder
  U->>B: build celadon 或 verify celadon
  B->>F: 编译并运行 target/celadon
  F->>F: bind_controls 与 build_film
  alt 验证
    F->>V: 检查 Scene
    V->>E: 按时间评估画面
    E-->>V: 视觉与布局信息
    V-->>U: 缺陷报告
  else 渲染
    F->>E: 请求指定帧或时间范围
    E->>H: 画面缓冲及渲染参数
    H-->>U: still 或视频文件
  end
```

## 与已有工具的对比

- [Remotion](remotion.md)：React Composition + 浏览器渲染，适合图表、网页动效和数据模板；Bloodshot 更强调原生编译、内置三维建模与渲染、逐帧程序化验证。两者都不是 VLA/WAM 或机器人控制器。
- 与生成式视频模型区分：Bloodshot 的镜头和资产由代码描述，复现取决于固定输入/编译与运行环境，不依赖从文本随机采样新的视觉世界。

## 局限与风险

- 0.1.0 早期项目，API 不保证兼容；平台功能不等价，Linux 某些合成、跟踪、调整层及 LUT 尚有缺口，Windows x64 实验支持。
- MIT 许可不自动覆盖所有使用的第三方字体、素材与媒体编码器；再分发时核对对应条款。
- 项目给出示例与仓库 QA 框架，无独立物理精度或机器人策略成功率证据。本次核对核心文档和代码，四个 Bash 入口语法校验通过、Linux 发布归档清单校验通过；未安装编译器、未运行媒体渲染或性能测试。

## 关联页面

- [视频生成与编辑流程](../methods/video-generation-workflow.md)
- [Agent Skill 封装](../methods/agent-skill-packaging.md)
- [Remotion](remotion.md)

## 参考来源

- [官方实现与架构归档](../../sources/repos/bloodshot.md)

## 推荐继续阅读

- [官方 README](https://github.com/anomalyco/bloodshot)
- [首个电影教程](https://github.com/anomalyco/bloodshot/blob/46eed9c0a48bceb3b19e3b70a30720e9b6d99d0b/skills/bloodshot/references/first-film.md)

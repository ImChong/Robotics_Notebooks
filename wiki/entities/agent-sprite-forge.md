---
type: entity
project_id: agent-sprite-forge
code: https://github.com/0x0funky/agent-sprite-forge
repository_owner: 0x0funky
tags: [repo, agent-skill, coding-agents, pixel-art, game-development, graphics, open-source]
status: complete
updated: 2026-12-28
summary: "Agent Sprite Forge（ASF）是五项可安装的二维游戏美术 Agent Skills，调用现有媒体模型生成原画/动作，再用确定性脚本统一像素、时序、碰撞与引擎导出。"
original:
  - ../../sources/repos/agent-sprite-forge.md
sources:
  - ../../sources/repos/agent-sprite-forge.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/coding-agent-verification-loops.md
  - ./pixelcore.md
  - ./pixelfx.md
  - ./godot-mcp-ivanmurzak.md
---

# Agent Sprite Forge（ASF）：AI Agent 的二维游戏美术生产技能

[中文版 README](https://github.com/0x0funky/agent-sprite-forge/blob/main/README.zh-CN.md) · [v1.1.2 发布](https://github.com/0x0funky/agent-sprite-forge/releases/tag/v1.1.2)。维护者 0x0funky，MIT；核对固定 Git 提交 `6b4e565a14712af701d94acd13cdbbeb1633d14a`（2026-12-28）。

## 一句话定义

ASF 把角色母图、动画、图块、场景和可玩的浏览器关卡组织为五项技能：Agent 规划并调用第三方生成模型，Python/JS 工具负责抠图、稳定角色比例、像素化、碰撞和导出；**本身不是图像或视频大模型**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| ASF | Agent Sprite Forge | 二维美术技能集合 |
| CLI | Command-Line Interface | 已登录的本地客户端调用媒体能力 |
| FX | Visual Effects（特效） | 可作为独立素材或代码驱动效果 |
| QA | Quality Assurance | 对格线、颜色、时序、可通行性等自动检查 |
| HD-2D | High-Definition 2D | 像素人物与景深、光照舞台组合 |
| I2V | Image-to-Video | 从同一角色母图生成单个动作视频 |

## 为什么重要

可把一次性生成结果变成可追踪、可重跑、可局部修复的工程资产，而非仅输出一张好看的图。对机器人研发可借鉴其资产约束、状态机数据与可达性验证的组织思想，但 2D 游戏地图不能当作具备真实尺度、物理参数、碰撞体、关节约束或传感器一致性的机器人仿真环境。

## 核心原理

| 技能 | 处理对象与输出 |
|---|---|
| `generate2dsprite` | 候选母图、关键姿势、精灵图、物品/图标/特效；固定配色、网格、尺寸，Aseprite JSON、Godot SpriteFrames/Sprite3D |
| `video2dsprite` | 默认每个动作单独 I2V 或用户已有视频 → 抠图、对位、循环或重新定时 → `animation.json` 3.0、PNG、WebM alpha、packed MP4 |
| `generate2dmap` | 俯视/横版、地形图块、道具包、景深背景和 HD-2D 场景；布局、碰撞及出入口作为独立数据，`map_bundle.v2`、Tiled/Godot/LDtk、HTML |
| `generate2dmedia` | 根据账户能力、模型约束与用户偏好选择 API 或本地 CLI；输出路由、模型、媒体 SHA-256、估算费用、任务记录 |
| `codeart2d` | PixelSpec、SVG、骨架、FX、图块和地图的确定性代码绘制；只有明确要求或没有媒体路由时采用，并披露其非图像模型生成 |

### 从画面到资产

`master_still.py` 先生产候选原画，批准一张之后作为各动作唯一身份与比例基准。视频路径对每个动作生成/获取独立 clip，`sprite_set.py` 做最多三次 take 的门槛与修复，软抠图、固定注册变换、测量步态循环、重定时命中事件，再由 finish 脚本做 HD（默认）、pixel 或 hibit。普通像素动作可把视频的损坏帧标出并局部重画；v1.1 增加 `painted_motion.py`，让图像模型从文字与角色生成关键姿势及中间帧，显式标记手脚、读回 1x 像素网格、恢复配色并检查滑步。不把视频帧率当作游戏逻辑或物理控制频率。

另一条路线是代码生成简单立体/骨架作为绘画引导：`solid_forms.py` 从模型绘制的投影视图恢复颜色，生成 32 个视角与分块碎片；`eight_ways.py` 五方向绘制加三方向镜像，输出八方向站立/步行与法线贴图。这不等价于通用三维重建，法线来自模板形状而非所有绘制细节。

### 源码运行时序图

```mermaid
sequenceDiagram
    participant A as Agent
    participant R as route_media.py
    participant M as 外部媒体模型
    participant P as 确定性处理脚本
    participant Q as QA与人工复核
    participant E as 游戏资产或网页
    A->>R: 原画或动作请求与参考
    R->>R: 按能力解析API或CLI
    R->>M: 已授权路由调用
    M-->>R: 图片或视频
    R-->>A: 文件、SHA256、路由与费用记录
    A->>Q: 母图确认
    A->>P: 分割、注册、像素化、动作或地图数据
    P->>Q: 格线、配色、循环、可达性检查
    alt 数值或视觉检查有问题
        Q-->>A: 局部修复或明确拒绝
    else 通过并人工确认
        Q->>E: 资源文件、时序、碰撞或HTML
    end
```

实际入口包括 `route_media.py:resolve/generate`、`master_still.py:run_takes`、`sprite_set.py`、`map_nav.py:check_bundle` 与 `export_engine.py`；不存在所有项目共用的单个端到端模型调用。无媒体路径返回 `no-route`、退出码 3，由上层决定是否使用明确披露的代码绘画，不伪装成模型生成。

## 工程实践

### 真实能力与代价（作者报告，非通用基准）

| 原文案例 | 结果与条件 |
|---|---|
| 同一 51×90 像素角色、两个动作 | Codex 6 张图/13 min；Grok 3 段视频/22 min；Claude+Codex 12 张图/101 min；Claude+Codex+Grok 13 张图、2 段视频/65 min。每组只有一次，包含各自修复与报告，展示场景/光效后加，不是模型速度排名。 |
| 八方向与 Godot | 作者试验 56 行小人，5 方向绘制、3 方向镜像；5 组资源共 149 张绘画/20 clips 在 Godot 4.5.1 无窗口加载，检查帧数、时间、循环，未在编辑器视觉场景验收。 |
| 可玩场景 | 作者制作单 HTML 约 14–21 MB，Chrome/Edge 一台 Windows 11 RTX 4090。HD-2D/有深度横版需 Blender 4.2+（实测 5.2.5）；俯视地图不需 Blender。游戏逻辑、叙事与角色交互仍需 Agent/开发者编写。 |

本次独立验证：Linux 环境以临时 HOME、无实际 API 凭证运行原仓库五个离线 pytest 文件（route_media、codeart2d_pixelspec、map_nav、export_godot、install_skills），**152 passed、1 performance 项排除**。路由测试使用模拟服务/CLI，确定性绘图和地图/导出检查真实执行；未请求真实模型、安装到用户电脑或运行浏览器游戏。

### 运行条件与成本

Python 3.10+、NumPy、Pillow、SciPy（部分工具可省）。视频管线需 FFmpeg 5.1+、VP9/x264；部分 SVG/JS、Blender 及浏览器另有依赖。Claude Code 插件 manifest 与五个 skill 目录，或 `tools/install_skills.py` 安装到 Codex/Grok/通用 Agents；安装会备份与记录哈希，不应盲装不可信代码。

`route_media.py` 默认先尝试已配置的 OpenAI/Gemini/xAI/BytePlus/fal.ai API，再试已登录的 Codex/Antigravity/Grok CLI；图片和视频能力不同，Codex/Antigravity 在该项目文档环境中无视频路线，Grok-only 的角色走视频路线而非 v1.1 的立体/多方向绘画。订阅无 API key 不等于免费或无限；API 失败仅在干净账号拒绝等情形回退，已接受/结果不明任务与拒绝不应重复付费调用。账本 `.forge/ledger.jsonl` 记录估价，默认无费用上限，实际生成应先确认价格与授权，显式设置预算/调用次数，切勿把 key 放入仓库或提示词。

## 局限

- **作品质量不等于 QA 成功。** 数值量测不能判断脸、手、身份、审美或运动可信度，仍需人工审阅；不同外部模型、分辨率、平台、镜像不保证同等效果。
- **游戏网页不等于完整引擎工程。** Godot/LDtk/Tiled 等作为资产或布局导出，许多编辑器实景及移动设备未验证；灯光、风、水等场景效果不能自动完整迁移。导航检查针对二维逻辑碰撞，不能证明画面障碍正确或机器人可走。
- **不是自带权重或无网络生图。** API/已登录 CLI 依赖外部账户能力；本地可直接执行的是素材处理、校验及有限的程序化绘图。MIT 仅覆盖本库代码文档，不覆盖模型生成内容、外部参考素材或第三方条款。可选 `pixelfx` 是独立 MIT 项目，无代码内置；保留生成的 `CREDITS.txt`。
- 作者比较在特定 Windows、模型、单次样例下获得，不表示 Ubuntu、RTX 3070、移动端或整套游戏的吞吐。

## 结论

- 最值借鉴的是清晰的技能分工、确定性后处理和审阅门禁，而不是新媒体模型。
- 把生成过程与数据契约分开，能以较小成本定位错误并局部重做。
- 游戏资产生成、可玩性和机器人仿真资产的物理正确性需分别验收。
- 可与 Godot 的编辑器工具衔接，但不是该编辑器的自动控制接口。

## 关联页面

- [Agent Skill Packaging](../methods/agent-skill-packaging.md)：技能包装与安装检查。
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)：生成结果必须有可复核的门禁。
- [Pixelcore](./pixelcore.md)：程序化像素游戏引擎与制作技能；ASF 默认外部生成+确定性处理。
- [pixelfx](./pixelfx.md)：ASF 可选的独立特效渲染库。
- [Godot MCP](./godot-mcp-ivanmurzak.md)：编辑器/运行时操作与资产制作管线不同。

## 参考来源

- [固定版本原始仓库与验证归档](../../sources/repos/agent-sprite-forge.md)
- [作者中文 README](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/README.zh-CN.md)
- [作者已知限制](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/docs/known-limitations.md)

## 推荐继续阅读

- 先读项目 [五技能工具索引](https://github.com/0x0funky/agent-sprite-forge/blob/6b4e565a14712af701d94acd13cdbbeb1633d14a/docs/tools.md)，再选择实际需要的资产管线。

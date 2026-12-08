---
type: entity
project_id: xikhar-pixelcore
code: https://github.com/xikhar/pixelcore
status: complete
updated: 2026-12-08
tags: [agent-skill, pixel-art, webgl2, game-development]
summary: "为编码智能体提供像素画、2D 游戏与动画的制作流程，随附 WebGL2 程序化渲染引擎、模板及截图录制工具。"
original:
  - ../../sources/repos/xikhar-pixelcore.md
sources:
  - ../../sources/repos/xikhar-pixelcore.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/coding-agent-verification-loops.md
---

# Pixelcore：像素游戏与动画制作技能 | Pixel Art Games and Animation Agent Skill

## 一句话定义

Pixelcore 是一项面向编码智能体的制作技能。它把文字或参考图转成可编辑的像素场景，并配套 WebGL2 引擎、Node 工具和交付检查。它不是单独的图像生成模型。

## 英文缩写速查

| 缩写 | 英文全称 | 本项目中的作用 |
| --- | --- | --- |
| WebGL2 | Web Graphics Library 2 | 浏览器内绘制和计算 2D 光照 |
| HUD | Heads-Up Display | 游戏画面的界面叠层 |
| GIF | Graphics Interchange Format | 可选动画导出格式 |

## 为什么重要

它把“画出来”和“检查能否交付”放在同一工具链内。底色、法线、灯光和遮挡可分开看，便于查出是形状、材质还是光照出了问题，而不是只看最后一张截图。

## 核心原理

- 先按图层和可见物体定规划，再用形状、表面方向和材质组成像素场景。世界场景的阴影和光斑主要由 2D 延迟光照计算，最后映射到有限调色板；人物工具包存在在底色画入形体色调的例外。
- 固定时间步长和整数像素尺度用于减少抖动；可以按输出时间逐帧采样而不是实时录屏。模板和质量检查按静帧、循环动画、影片、游戏、人物和 UI 分流。
- 图库区分引擎实拍帧和仅借风格生成的图片。后者不能作为引擎实际渲染效果的证据。

```mermaid
flowchart LR
    A["简报或参考素材"] --> B["选择交付物并建立场景方案"]
    B --> C["搭图层、形体、材质和光源"]
    C --> D["查看分层诊断视图并修订"]
    D --> E["录制或打包"]
    E --> F["检查接缝、画面错误与交付限制"]
```

## 工程实践：安装与运行

以下为官方 README 提供的安装方式，本次仅归档，未执行：

```sh
npx skills add xikhar/pixelcore
npx skills add xikhar/pixelcore -g
npx skills add xikhar/pixelcore -a claude-code
```

不带参数默认针对当前项目；`-g` 改为当前用户的全局范围，`-a claude-code` 用于选择 Claude Code，而不是扩大安装范围。手动给 Claude Code 安装时，将 `skills/pixelcore/` 拷贝至 `~/.claude/skills/pixelcore/`。重现指定版本时应先核对实际来源提交；上述简写本身没有锁定到 v0.2.0。

查看产物需要 WebGL2；运行截图和录制脚本需要 Node.js 22+ 与 Chrome/Chromium。引擎自身不依赖 npm 包，和用 `npx` 下载技能是两件事。MP4/GIF 编码需要 ffmpeg，缺失时录制工具可输出 PNG 帧。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as 编码智能体
    participant S as new-project.mjs 与 ref.mjs
    participant B as 浏览器页面与 WebGL2 引擎
    participant C as shot.mjs 或 record.mjs
    A->>S: 按交付类型选模板并读取对应参考
    S-->>A: 项目入口、模板场景及本地引擎
    A->>B: 加载页面和编辑后的场景
    C->>B: 设定时间或推进固定步长，再截图
    B-->>C: 返回最终帧或分层调试图
    C->>C: 检查接缝，或将逐帧 PNG 交给 ffmpeg
    C-->>A: 图像或视频及检查记录
```

## 局限

分层视图、接缝与严格截图检查能发现实现错误，但不能替代风格审阅。它面向 2D 程序化像素图形，不替代通用 3D、矢量或写实制作工具；本次静态核对不代表已验证具体设备的渲染或编码能力。

## 关联页面

- [Agent Skill 封装](../methods/agent-skill-packaging.md)：对照技能说明、按需参考资料与共存脚本。
- [Coding Agent 验证循环](../methods/coding-agent-verification-loops.md)：对照截图、错误统计和交付验收。

## 参考来源

- [Pixelcore v0.2.0 官方文档、源码与 MIT 许可](../../sources/repos/xikhar-pixelcore.md)

## 推荐继续阅读

- [v0.2.0 兼容性与已知限制](https://github.com/xikhar/pixelcore/blob/d6ed15e496217985402e6ef0f6c37bb6d35d7b42/CHANGELOG.md)

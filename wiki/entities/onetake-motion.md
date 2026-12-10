---
type: entity
project_id: onetake-motion
code: https://github.com/feitangyuan/onetake
project: https://onetakemotion.com/
institutions: [independent-maintainer]
tags: [agent-skill, procedural-animation, video, coding-agent]
status: complete
updated: 2026-12-10
summary: "把产品动效写成可按时定位的 HTML 构图，让可追踪的元素承接段落，再用规则检查连续性、节奏、构图和音频。"
original:
  - ../../sources/repos/onetake.md
sources:
  - ../../sources/repos/onetake.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/coding-agent-verification-loops.md
  - ./fotor-agent.md
---

# onetake：一镜到底的程序化动效｜Continuous Motion Films with a Coding Agent

## 一句话定义

onetake 把产品发布片和 UI 演示做成可按时间定位的 HTML 构图，用镜头、组件和动画承接上一段，再通过规则验收；它不是从提示词直接生成像素的视频模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| UI | User Interface | 在片中重建的产品界面 |
| FPS | Frames Per Second | 草稿默认 30，最终预设 60 |
| DOM | Document Object Model | 浏览器构图中可枚举、定位的元素 |
| CV | Coefficient of Variation | 可用来检查人工给出的分段时长是否足够有变化 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 独立维护者（泡椒肥汤圆 / Patrick Tian） |
| 许可 | 免费版 PolyForm Noncommercial 1.0.0；商业授权另行提供 |

这是[技能封装](../methods/agent-skill-packaging.md)与[代码智能体验证闭环](../methods/coding-agent-verification-loops.md)结合的例子：同一技能包既给镜头设计方法，也提供可复查的检查输出。和托管的 [Fotor Agent](./fotor-agent.md) 不同，它暴露了本地构图、渲染和验收脚本。

## 核心原理

1. 参考片先按静止、变化节奏和音画切分做拆解；分镜不仅写每段内容，也标记哪个视觉元素运动、缩放或变形后承接下一段。
2. 智能体写 HTML、Canvas 或 WebGL 构图，通过时间定位接口连续求值；镜头作为同一个时间轴的属性。草稿与最终预设分别是 1080p30 和 4K60。
3. 连续性探针用可见面积和不透明度加权的元素交并程度找替换窗口；同一标识运动或缩放可承接，明显静止锚点得半分，无承接得零分。只给点没有面积时无法判定承接。
4. 验收器把连续性、节奏、静止、音频、构图、拖影分开报；有些检查需要 composition 文件、分段时间或参考片才能启用，不应把缺参数当检查通过。

```mermaid
flowchart LR
    A["拆参考与节奏"] --> B["分镜与承接体"]
    B --> C["单时间轴构图"]
    C --> D["草稿渲染"]
    D --> E["连续性与音画检查"]
    E -->|失败：按边界改构图| C
    E -->|通过后人工复看| F["最终成片"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    participant C as 构图 HTML
    participant R as render.py
    participant V as verify_promo.py
    participant P as probe.py
    R->>C: Chromium 按时间 seek 并截帧
    R->>R: 合成快门样本，用 FFmpeg 编码并写参数
    V->>R: 读取影片和渲染参数，检查节奏与音频
    V->>P: 提供构图时采轨迹
    P->>C: 读取 track 或自动提取元素
    P-->>V: 承接分、快移动作、出框记录
```

## 工程实践

用草稿检查需出现的文字是否可读、主体是否出框，再决定是否出高分辨率版本。核对时载入同一份构图和渲染参数；有改文案则重审读字窗口。已用四组固定合成轨迹验证原评分函数；没有运行整个渲染器或安装这个技能。

## 局限与风险

- 分数是小范围规则验收，不替代人眼审片，也不证明镜头没有剪切：显式切点、快切组和末尾过渡等有豁免；没有被检测到的替换边界也可能得 1.0。
- 免费仓库使用非商业许可。公司或付费客户用途不能仅根据源码公开断定获得授权，音乐、字体及素材亦有各自许可。
- 公共版能够做关键帧镜头，但不能把商品页展示的 Pro 专属操作器或案例完整源码当作免费版功能。

## 关联页面

- [Agent Skill 封装](../methods/agent-skill-packaging.md)
- [Fotor Agent](./fotor-agent.md)
- [代码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [作者仓库固定版本、许可证和源码核对](../../sources/repos/onetake.md)

## 继续阅读

- [Pixelcore：像素动效技能包](./pixelcore.md)

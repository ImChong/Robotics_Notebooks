---
type: entity
project_id: nobody-webgpu
code: https://github.com/EddizEge/nobody
project: https://lab.edizegemercan.com/posts/nobody/
tags: [webgpu, graphics, soft-body, simulation, human-avatar]
status: complete
updated: 2026-12-28
summary: "以 TypeScript、WebGPU 与 Web Audio 在浏览器本地生成一个可改变年龄、表情和局部物理状态的交互式虚拟人物。"
original: ../../sources/repos/nobody-webgpu.md
sources:
  - ../../sources/repos/nobody-webgpu.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/visual-3d-reconstruction.md
  - ../methods/coding-agent-verification-loops.md
---

# Nobody：WebGPU 实时程序化虚拟人

[官方代码](https://github.com/EddizEge/nobody) · [作者文章](https://lab.edizegemercan.com/posts/nobody/) · [交互演示](https://lab.edizegemercan.com/play/nobody/)

## 一句话定义

以浏览器本地 GPU 计算为核心，把年龄插值、面部软组织、皮肤光学、头发、眼睛、衣物和液体效应组合成可操作的虚拟人物，而非从视频流播放生成的脸。

## 英文缩写速查

| 缩写 | 英文 | 意义 |
|---|---|---|
| GPU | Graphics Processing Unit | 并行图形计算 |
| WGSL | WebGPU Shading Language | 渲染及计算着色器 |
| FACS | Facial Action Coding System | 面部表情动作编码 |
| SDF | Signed Distance Function | 隐式形状表示 |
| LTC | Linearly Transformed Cosines | 面光源着色近似 |

## 为什么重要

浏览器可把可交互形状、表情及环境响应统一为数据与物理模拟，而非仅展示静态照片。对具身仿真有启发：将渲染表现和碰撞/力学模型独立验收，不能因为视觉逼真就认定接触物理准确。

## 核心原理

- 控制网格经过三级细分；固定拓扑上的年龄、表情位移让皮肤附着结构保持对应。四年龄锚点为 8/24/58/90 岁，src/yas/yas.ts 通过分段平滑权重混合，58 岁是参考；README 说明力学求解在参考头部上进行再映射到年龄外观。
- src/cizici/renk.ts 根据黑色素、血量和含氧量，以 31 波段计算肤色；其他着色器处理次表面传播、微观表面和湿润效果。
- GPU 软组织求解标称步长 1/480 秒，src/fizik/kur.ts 按累积时间分配子步、运行 hazirla/basla/coz 计算阶段，弱卡且状态安静时可合并细子步；渲染帧率与物理步频不等同。
- README 声称约 16.5 万顶点、51,855 四面体、23 条肌肉控制、197,162 根毛发及一杯水 34,800 粒子；这些规模不代表经过医学或工程接触精度认证。模型还利用测量自 AI 生成肖像的数值表，并非仅用公式从零推导、也不是实时调用生成模型。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 用户输入
    participant P as ana.ts 主页面
    participant W as sahne_isci.ts 场景 Worker
    participant G as WebGPU 求解和渲染
    U->>P: 年龄、触摸、工具和视角
    P->>W: 事件及 OffscreenCanvas
    W->>W: 年龄权重和行为更新
    W->>G: 组织变形子步、输出绘制缓冲
    W->>G: 皮肤、眼睛、头发与环境渲染
    G-->>U: 当前交互帧
```

实际入口 ana.ts 启动场景 Worker 和计算 Worker，后者在初始化期间生成皮肤等资源；Vite 插件将 Worker 脚本压缩嵌入 HTML，运行时通过 Blob、解压流启动。页面 UI 与主要计算线程分离。

## 工程实践

- 官方推荐 Node 20.19+（20 系）或 22.12+；README 声称 build 约 3.3 MB 单 HTML，运行时无需外部库，需安全上下文及支持 WebGPU、Float16Array 和每 shader stage 9 storage buffers 的设备。
- 实测仅限固定源：官方 count-lines 脚本 17,477 行/392 个可达源文件；直接导入 age 模块，四锚点与 0–100 步进 0.1 的权重不变量及基准年龄混合断言通过。
- RTX 4060 Ti、RTX 2060、RX 580 表现与首次初始化时间、约 4 GB 内存为作者报告，未本地复现浏览器帧率或打包结果。MIT 源码和第三方 notice 应一起遵守。

## 局限

并非机器人数字孪生或可用临床的生物力学模拟。生成肖像原始文件及测量脚本缺失，表格虽然公开却不能重复整个数据取得过程。作者称 Claude Code 参与生成源代码，这不是独立模型质量评测。未运行 GPU、完整构建、浏览器网络审计或实机实验。

## 结论

Nobody 的可借鉴之处是单 HTML 本地交互、GPU 多系统耦合与可修改的参数化形状；若迁移到机器人仿真，仍需额外验证材质、动力学、接触和校准。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)（对照：不是多视图重建）
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)（视觉资产与物理验收区分）
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)

## 参考来源

- [官方代码归档](../../sources/repos/nobody-webgpu.md)

## 推荐继续阅读

- [固定提交源码](https://github.com/EddizEge/nobody/tree/92cc8d2ab8a786dc62e78721d5c5da79521201b8)
- [官方互动展示](https://lab.edizegemercan.com/play/nobody/)

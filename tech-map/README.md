# 技术栈地图总览

本目录用于承载 `Robotics_Notebooks` 的技术栈地图、模块依赖关系、标准化模块卡片，以及研究方向导航。

## 核心内容

- [全栈技术域总览](overview.md)
- [模块模板](modules/module-template.md)

```mermaid
flowchart LR
  OV["全栈技术域总览<br/>(overview.md)"] --> MOD["标准化模块卡片<br/>(modules/module-template.md)"]
  OV --> DIR["问题驱动研究方向导航<br/>(research-directions/README.md)"]
  MOD --> DIR
```

---
type: entity
tags: [motion-retargeting, humanoid, mocap, hmi-opensource-table, repo, linux-foundation]
status: complete
updated: 2026-12-07
summary: "WHAM：从移动相机单目视频联合恢复SMPL人体姿态、像素对齐运动和世界坐标轨迹，显式利用相机运动与足地约束减少漂移；官方实现适合产生重定向前的人体参考，不输出机器人控制。"
related:
  - ../concepts/motion-retargeting.md
  - ../methods/motion-retargeting-gmr.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/papers/wham_arxiv_2312_07531.md
  - ../../sources/repos/wham-world-human-motion.md
  - ../../sources/repos/humanoid-motion-intelligence.md
arxiv: "2312.07531"
original:
  - ../../sources/papers/wham_arxiv_2312_07531.md
---

# WHAM: Reconstructing World-grounded Humans with Accurate 3D Motion · 世界坐标人体运动重建

[WHAM](https://github.com/yohanshin/WHAM) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「动作数据与重定向」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

从移动相机单目视频联合恢复SMPL人体姿态、像素对齐运动和世界坐标轨迹，显式利用相机运动与足地约束减少漂移；官方实现适合产生重定向前的人体参考，不输出机器人控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WHAM | World-grounded Humans with Accurate Motion | 从视频估计人体姿态和全局运动 |
| MoCap | Motion Capture | 人体动作采集，常作重定向上游 |
| IK | Inverse Kinematics | 由任务空间目标求关节角 |
| SMPL | Skinned Multi-Person Linear Model | 参数化人体网格与姿态 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「动作数据与重定向」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | 动作数据与重定向 |
| 官方入口 | https://github.com/yohanshin/WHAM |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 从移动相机单目视频联合恢复SMPL人体姿态、像素对齐运动和世界坐标轨迹，显式利用相机运动与足地约束减少漂移；官方实现适合产生重定向前的人体参考，不输出机器人控制。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 论文机制与验证

二维关键点序列先用 AMASS 训练的运动网络提升为三维姿态，再融合视频特征估计 SMPL 姿态及体形；同时利用相机角速度和人体局部运动恢复全局轨迹，最后利用足地接触修正根部速度。正文表 1 的人体姿态/形状评估与表 3 的 EMDB 世界坐标轨迹评估不能混为一项；补充材料完整在线流程约 9 fps（包含前处理，非任意硬件承诺）。

```mermaid
flowchart LR
  A["移动相机单目视频"] --> B["人物跟踪与二维关键点"]
  A --> C["图像特征"]
  A --> D["SLAM 相机角速度"]
  B --> E["时序运动提升"]
  C --> F["姿态和体形融合"]
  E --> F
  F --> G["世界朝向与根部轨迹"]
  D --> G
  G --> H["足地接触修正"]
  H --> I["世界坐标 SMPL 运动"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as demo.py
  participant B as 视频及跟踪输入
  participant C as WHAM 网络
  participant D as 三维运动输出
  A->>B: 读取视频并准备所需跟踪特征
  A->>C: 构造模型并处理跟踪序列
  C->>A: 返回相机或世界坐标的运动估计
  A->>D: 保存重建结果供后处理与显示
```

以 WHAM 的视频重建 demo 为例。

> 核对依据（2026-12-07）：[`yohanshin/WHAM@2b54f779`](https://github.com/yohanshin/WHAM/tree/2b54f7797391c94876848b905ed875b154c4a295) 的 [`README.md`](https://github.com/yohanshin/WHAM/blob/2b54f7797391c94876848b905ed875b154c4a295/README.md)、[`demo.py`](https://github.com/yohanshin/WHAM/blob/2b54f7797391c94876848b905ed875b154c4a295/demo.py)。

## 工程实践

1. **先核入口类型**：若是 GitHub/Gitee 仓库，从 README 的安装、训练与部署章节入手；若是项目页/论文，先确认是否已挂代码或权重。
2. **对齐本体与接口**：人形项目需核对关节顺序、控制频率、观测契约与仿真后端（Isaac / MuJoCo 等）是否与本机栈一致。
3. **按主表定位做消融**：主表强调的可分拆实验切口（例如只换重定向约束、只换部署层）应优先验证，避免一上来全链路重训。
4. **记录开源边界**：若仅有权重、Sim2Sim 或说明文档，不要假设训练管线可复现。

| 检查项 | 建议 |
|--------|------|
| 许可与星标时效 | 以官方仓库页面为准 |
| 支持机器人 / 仿真 | 读 assets 与 task 配置 |
| 真机入口 | 查找 SDK、ROS、ONNX/JIT 导出说明 |

## 局限与风险

- **未覆盖所有动作和接触**：补充材料 G 指出滑板、骑车等超出训练分布，且只建模足部接触；手撑或遮挡时可能漂移、滑动。人体输出须经重定向与动力学筛查才适用于机器人。
- **开源状态可能变化**：标为待发布的项目后续可能放码；已开源仓库也可能拆分或迁移路径。
- **不要与同名论文页混淆**：若本库另有 `paper-*` 深读页，以论文页承载方法细节，本实体页侧重工程入口与选型。

## 关联页面

- [motion-retargeting](../concepts/motion-retargeting.md)
- [motion-retargeting-gmr](../methods/motion-retargeting-gmr.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [DeepMimic: 示例引导的技能学习](../methods/deepmimic.md) — 人体轨迹经过重定向后才可能作为物理跟踪参考，WHAM 本身不输出控制策略。

## 参考来源

- [论文原文核对](../../sources/papers/wham_arxiv_2312_07531.md)
- [WHAM 来源归档](../../sources/repos/wham-world-human-motion.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/yohanshin/WHAM)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)

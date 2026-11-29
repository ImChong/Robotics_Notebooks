---
type: entity
project_id: oneocean-marine-robotics-benchmark
arxiv: "2611.34925"
project: https://nebulis-lab.com/OneOcean/
code: https://github.com/NEBULIS-Lab/OneOcean
tags: [paper, simulation, benchmark, navigation, marine-robotics, hkust-gz, sjtu, tencent]
status: complete
updated: 2026-11-29
summary: "OneOcean 将地形、实源水平海流和可选潮流统一为可追溯 NetCDF，同一套十项任务支持无头量化和 HoloOcean 场景后端；不等于完整水动力或海试。"
original:
  - ../../sources/papers/oneocean_arxiv_2611_34925.md
sources:
  - ../../sources/papers/oneocean_arxiv_2611_34925.md
  - ../../sources/repos/oneocean.md
related:
  - ../methods/engineering-simulation-workflow.md
  - ../methods/robot-navigation-workflow.md
  - ../overview/hub-embodied-eval-benchmark.md
  - ../entities/paper-closed-loop-ocean-sampling.md
---

# OneOcean：以海洋环境数据驱动的海洋机器人仿真套件与基准 / One Ocean, Many Tasks: A Data-Grounded Simulation Suite and Benchmark for Marine Robotics

## 一句话定义

把可追溯的水深和海流数据变成共享环境输入，让同一套十项水下或水面任务既能批量跑，也能放进具体水下场景复查。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| GEBCO | General Bathymetric Chart of the Oceans | 地形水深来源 |
| GOPAF | Global Ocean Physics Analysis and Forecast | Copernicus Marine 的海流数据产品 |
| NetCDF | Network Common Data Form | 带时间、深度、经纬度维度的环境产品 |
| DoF | Degrees of Freedom | 核心后端提供 3–6 自由度的工程动力学 |
| BC | Behavior Cloning | 学习启发式动作的作者基线 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Shuaijun Liu、Qifu Wen、Xingwei Chen、Xinwen Hu、Feiyang You、Sijia Chen、Ningxin Su |
| 机构 | 香港科技大学（广州）、波士顿大学（Boston University）、上海交通大学（Shanghai Jiao Tong University）、腾讯（Tencent） |
| 论文 | [arXiv:2611.34925v1](https://arxiv.org/html/2611.34925v1)，2026-11-25 |
| 资源 | [项目](https://nebulis-lab.com/OneOcean/) · [MIT 源码](https://github.com/NEBULIS-Lab/OneOcean) · [开放环境数据](https://doi.org/10.5281/zenodo.18837700) |

## 为什么重要

同一条期望相对速度遇到不同海流会给出不同地面轨迹。把流场输入、坐标、执行协议和任务成功条件一起固化，可以区分控制器抗扰不足、任务规划不良和评测输入差异。

## 核心原理

1. **环境产品。** 对齐 GEBCO 地形、GOPAF 东/北向水平海流、时间和深度坐标及可选潮流；保留来源、产品版本和切片索引。掩码表示不可用或越界位置，不是权威海岸线；tiny 只有一个近表层，较大产品有 26 深度层。
2. **任务契约。** 到目标、定点、路线与深度跟踪测试抗扰；扫测、管线巡检测试覆盖或识别；编队、表面清理、协同起吊和鱼群围护测试协作。三级难度一起改变扰动、精度、范围或协调条件，不是只有流速变化。
3. **分工明确的双后端。** 无头核心用固定时间与深度切片做受控量化；外部后端在封装场景中推进时序海流，对照任务的可移植性。环境坐标为 East/Depth-down/North；不要直接与 ROS 常用 ENU 坐标混用。

```mermaid
flowchart LR
  A["GEBCO 水深与 GOPAF 水平海流"] --> D["共享 NetCDF 与数据来源"]
  D --> N["固定时间与深度切片"]
  D --> T["随数据时钟变化的海流"]
  N --> C["核心无头基准"]
  T --> H["HoloOcean 场景执行"]
  K["十项任务及终止约束"] --> C
  K --> H
  C --> R["统一指标与可追溯运行记录"]
  H --> R
```

## 源码运行时序图

按[固定版本](https://github.com/NEBULIS-Lab/OneOcean/tree/c20c3c44a4a9bbf4b84eb17a82a9a74376566414)的 headless 单回合默认内置控制器分支，不包含可选 ROS 2 与外部渲染。

```mermaid
sequenceDiagram
  participant X as export_drift_cache
  participant F as NetCDF 与 NPZ
  participant R as cli.run.main
  participant E as HeadlessOceanEnv
  participant C as compute_actions
  participant L as HeadlessRecorder
  X->>F: 读取 utotal 与 vtotal 并保存固定切片和索引
  R->>E: 构造 EnvConfig 并按种子 reset 任务
  E->>F: 加载 CachedDriftField
  E->>L: 写运行配置
  loop 未成功且未超时
    R->>E: step()
    E->>C: 传位置、目标和局部海流
    C-->>E: 相对速度命令
    E->>E: 限幅并按动力学和约束更新
    E->>L: 按 stride 保存轨迹、动作与数据索引
    E-->>R: 返回 done 与任务指标
  end
  R->>E: close 记录流
  R->>R: 写 metrics 和 manifest，可选校验目录
```

## 实验与评测

| 设置 | 原文结果 | 怎么读 |
|---|---|---|
| 无头核心 6DoF，十任务 | 启发式 Tier 2/3 为 84.6%/29.0%；BC 为 58.6%/6.0% | 每任务每级 50 回合，任务间宏平均；不能只比较成功率 |
| 加倍海流的三个规划任务 | 平均启发式 65.8%、BC 45.0%、ChatGLM3-6B 55.0% | LLM 只给高层提议，底层控制及安全检查不变；格式通过不等于计划有效 |
| 外部场景路线跟踪 | 四景平均 Tier 2/3 为 44.2%/24.2% | 各场景每级 30 次，跨后端移植验证，不是架构匹配的性能排名 |

## 与其他工作对比

- HoloOcean 提供封装场景和水下感知模拟；OneOcean 的外部轨道复用它，不另发明渲染器，主要新增海流来源、任务契约和标准记录。
- [闭环海洋采样](paper-closed-loop-ocean-sampling.md)以寻找观测目标为应用；OneOcean 提供可控制难度与可追溯流场的回归测试，但不替代现场协议。

## 工程实践

从公开数据先检查单位、掩码、坐标与时间/深度索引，再导出 NPZ 并用 `--validate` 核对记录完整性；批量运行时同时保留失败超时、任务进度、近碰和动作能量代理。MIT 代码与 Zenodo 数据许可证分别核对。作者开放两个轨道，HoloOcean 和重建海流产品的账号依赖额外配置。

## 局限与风险

核心对角 6DoF 不含附加质量、科氏力、恢复力、真实推进器分配或双向海流耦合；场景后端是单向扰动。潮汐的工程控制剖面和模拟污染场不能当实测环境标签。接口通过不等于海试性能，实验未标定真实设备能耗或安全性。

## 结论

OneOcean 的可复用部分是同一份海况数据合同、任务与记录接口，而不是水动力模型足以替代现场。

- 用固定切片定位控制差异，再用时序海流和几何场景检验移植。
- 把 near-collision、动作代理能量、推理成本和成功率分别报告。
- 上线前仍需平台动力学识别、故障注入及场地验证。

## 关联页面

- [工程仿真工作流](../methods/engineering-simulation-workflow.md) · [导航工作流](../methods/robot-navigation-workflow.md)
- [评测基准选型](../overview/hub-embodied-eval-benchmark.md) · [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)
- [机器人建模与数字孪生纵深路线](../../roadmap/depth-robot-modeling-digital-twin.md)

## 参考来源

- [OneOcean 原文归档](../../sources/papers/oneocean_arxiv_2611_34925.md)
- [固定源码与环境数据归档](../../sources/repos/oneocean.md)

## 推荐继续阅读

- [HoloOcean 官方文档](https://holoocean.readthedocs.io/)

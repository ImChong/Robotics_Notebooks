---
original: ../../sources/notes/inbound-health-200-r179-nordschleife-racer.md
type: entity
tags: [entity, racing, driving-game, three-js, open-source]
status: complete
updated: 2026-12-12
related:
  - ./drive-game.md
  - ./starter-kit-racing.md
  - ../overview/racing-drift-rl-open-source-landscape.md
  - ../methods/reinforcement-learning.md
sources:
  - ../../sources/notes/inbound-health-200-r179-nordschleife-racer.md
  - ../../sources/repos/nordschleife_racer.md
  - ../../sources/sites/yassin_app_nordschleife.md
  - ../../sources/papers/racing_drift_rl_open_source_landscape.md
summary: "yassinsolim/nordschleife-racer：TypeScript 纽北 arcade-sim 引擎，自研漂移物理 + Supabase 多人与排行榜；引擎 MIT 开源，车体 GLB 与全站宿主未入库。"
---

# nordschleife-racer

**nordschleife-racer** 是 **yassin.app** 背后的 **浏览器竞速引擎**：**TypeScript + Three.js** 实现程序化 **纽北** 单圈、**~4900 行** 车辆物理核心、**9 款** 真车参数化调校，以及 **Supabase** 驱动的多人 Lobby 与全球排行榜。

## 一句话定义

> 读代码在本仓，**玩完整功能在 [yassin.app](https://yassin.app)**：引擎 MIT 开源，但车体 mesh 与 Supabase 后端属于 **部分开源** 边界。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| TS | TypeScript | 引擎实现语言 |
| RWD | Rear-Wheel Drive | 后驱（如 M3）与 AWD 调校差异 |
| AWD | All-Wheel Drive | 四驱（如 AMG One） |
| GLB | GL Transmission Format Binary | 运行时加载的车体 3D 格式 |

## 为什么重要

1. **模块化引擎范例**：`RaceManager` 编排物理、赛道、输入、圈速、音频、漂移烟雾。
2. **漂移作为一等公民**：速度相关漂移模型 + `DriftSmoke` 特效，与 RL 漂移研究可读性互补。
3. **工程化测试**：Playwright 回归验证线上物理行为。

## 核心原理

| 能力 | 实现 |
|------|------|
| 单人计时 | 本地 `RaceManager` + `LapTimer` |
| 多人 | Supabase Realtime presence/broadcast |
| 幽灵 | 回放录制与对比 |
| 排行榜 | Postgres RLS；离线回退 solo |
| 赛道 | `NordschleifeTrack.ts` 程序化生成 |

## 开源状态（2026-08-23 项目页核查）

| 项 | 结论 |
|----|------|
| 引擎 TypeScript | **已开源** MIT |
| 本地独立构建 | **不完整** — 缺宿主 `Application`/`Resources`/`EventBus` |
| 车体 3D | **未入库**（第三方 mesh，线上加载） |
| 多人/榜 | 需作者 **Supabase** 部署 |

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant RM as RaceManager
    participant RV as RaceVehicle
    participant Trk as NordschleifeTrack
    participant Net as Supabase Realtime
    participant Audio as RaceEngineAudio

    RM->>Trk: 采样路面/检查点
    loop tick
        RM->>RV: 悬挂/漂移/换挡/恢复
        RV->>Trk: 轮端接地探测
        RV-->>RM: 位姿与轮胎状态
        RM->>Audio: RPM/油门 → 合成引擎声
        opt 多人模式
            RM->>Net: 广播/同步对手车
        end
    end
```

## 常见误区或局限

- **误区：`git clone` 即可复现 yassin.app 全功能** — 仓为 **引擎切片**；完整游玩用线上站。
- **局限：** 非 Gym API；程序化纽北与 drive-game 的 OSM 真几何路线不同，圈速**不可横比**。

## 关联页面

- [drive-game](./drive-game.md) — OSM 真几何 + 240 Hz 模拟器路线
- [starter-kit-racing](./starter-kit-racing.md) — Kenney 街机 GridMap 样板
- [赛车漂移 RL 开源景观](../overview/racing-drift-rl-open-source-landscape.md)
- [Robot Simulation Integration · 机器人仿真环境集成](../methods/robot-simulation-integration.md)：对照机器人仿真环境集成流程，理解如何把车辆动力学、赛道场景与状态输入组织为可运行的仿真闭环。
- [Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：参考 Sim2Real 迁移工作流，评估游戏级车辆物理参数与真实车辆动力学之间的模型误差边界。

## 参考来源

- [一手资料核对](../../sources/notes/inbound-health-200-r179-nordschleife-racer.md)。发布的是游戏引擎，宿主站与第三方车辆网格不是仓库交付；个人离线可用路径也与在线评分服务区分。 浏览器车辆模型和回归测试不等价于真实车辆控制验证或经认证动力学模型。

- [sources/repos/nordschleife_racer.md](../../sources/repos/nordschleife_racer.md)
- [sources/sites/yassin_app_nordschleife.md](../../sources/sites/yassin_app_nordschleife.md)

## 推荐继续阅读

- [yassin.app 在线游玩](https://yassin.app)
- 仓内 `Racing/Vehicle/RaceVehicle.ts` — 物理核心


## 工程实践

以[一手资料核对](../../sources/notes/inbound-health-200-r179-nordschleife-racer.md)为基准，先核对实验或接口配置，再比较结果。浏览器车辆模型和回归测试不等价于真实车辆控制验证或经认证动力学模型。

---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/flexiv_trainer.md
summary: "提供示范采集、训练任务和状态管理的应用层平台；固定版本使用 FastAPI 和独立训练任务入口。"
institutions:
  - flexiv
original:
  - ../../sources/repos/flexiv_trainer.md
---

# Flexiv Trainer｜非夕示范采集与训练平台

## 一句话定义

提供示范采集、训练任务和状态管理的应用层平台；固定版本使用 FastAPI 和独立训练任务入口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| API | Application Programming Interface | 主机程序调用接口 |
| HTTP | Hypertext Transfer Protocol | 客户端到服务端的请求接口 |
| GPU | Graphics Processing Unit | 训练设备之一 |

## 为什么重要

HTTP 请求接受并不等于训练已结束，更不代表策略通过部署检验。

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第五层** 分组。

## 核心原理

训练路由把请求交给 RuntimeManager.training，提供开始、暂停、恢复、停止与状态接口；训练任务文件另处理训练过程。 注意训练路由仅封装运行管理器，任务可失败、暂停或尚未落地检查点；页面状态不可替代设备端策略验收。

| 字段 | 内容 |
|------|------|
| 机构 | 非夕科技 |
| 类别 | VLA/操作模型 |
| 官方组织 | https://github.com/flexivrobotics |

## 工程实践

固定仓库与数据版本，先验证数据和动作约定，再监控训练状态与检查点；部署可独立验收。

固定 [源码快照](https://github.com/flexivrobotics/flexiv_trainer/tree/0588d77804c190f101c6f0ab5dac9268ddcff558) 核对配置和公开接口，再进入仿真或实机验证。

## 局限与风险

只检查应用和任务接口，不报告模型训练成功率、外部数据集许可或真机表现。

许可：根目录 Apache-2.0；外部训练数据、模型和二进制不由此一并授权。 本次仅静态核对。

## 源码运行时序图

入口：`flexiv-trainer-server`（即 `flexivtrainer.api.app:run`，启动后在 `http://127.0.0.1:8000/` 打开 Web UI；遥操作需配置 `FLEXIV_TRAINER_TELEOP_ROBOT_PAIRS`）

```mermaid
sequenceDiagram
    autonumber
    participant UI as Web UI 浏览器
    participant APP as FastAPI 应用 api/app.py 与 routes
    participant RT as runtime/manager.py RuntimeManager
    participant TS as teleop/service.py TeleopService
    participant TDK as flexivtdk TransparentCartesianTeleopLAN 闭源
    participant TR as routes/training.py 与 jobs/train_policy.py TrainingService
    participant SP as 子进程 lerobot-train 或 python -m lerobot
    APP->>APP: run() 打印横幅, uvicorn.run(app, host, port)
    APP->>APP: lifespan 启动 device-warmup 后台线程 (warm_up_devices)
    UI->>APP: POST /teleop/start (routes/teleop.py start_teleop)
    APP->>RT: runtime.teleop.start(zero_ft_sensor)
    RT->>TS: TeleopService.start(zero_ft_sensor)
    TS->>TS: initialize() 若未构造则 TransparentCartesianTeleopLAN(robot_pairs)
    TS->>TDK: Init() 每次 Start 前调用
    TS->>TDK: 设置 follower 刚度 (_apply_follower_stiffness)
    TS->>TDK: Start()
    TS->>TDK: 对每个 pair 调用 Engage(idx, False)
    TS-->>UI: TeleopSnapshot (started=true)
    UI->>APP: POST /training/start (routes/training.py start_training)
    APP->>TR: runtime.training.start(dataset_root, output_dir, policy_type, ...)
    alt 需要 B-spline 数据转换
        TR->>TR: 后台线程 _collect_conversion 调用 _conversion_command
    end
    TR->>TR: _build_training_command: lerobot-train 或 sys.executable -m lerobot.scripts.lerobot_train
    TR->>SP: _spawn_job_process: subprocess.Popen(command, stdout PIPE, cwd, env)
    TR->>TR: 启动后台线程 _collect_logs 收集作业日志
    TR-->>UI: 作业状态 (running)
    UI->>APP: GET /training/status 轮询
    UI->>APP: POST /training/stop
    APP->>TR: stop() 终止训练子进程
    UI->>APP: POST /teleop/stop
    APP->>TS: stop()
    TS->>TDK: Stop()
```

图依据：flexiv-trainer@0588d77（仓库 flexiv_trainer），README.md、pyproject.toml（[project.scripts] 入口）、src/flexivtrainer/api/app.py、api/routes/teleop.py（节选）、api/routes/training.py（节选）、teleop/service.py（节选）、jobs/train_policy.py（节选）。TDK 与 lerobot 内部闭源或未读，未运行代码。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)：对照相关方法与适用场景。
- [机器人策略学习流程](../methods/robot-policy-learning.md)：对照相关方法与适用场景。

## 参考来源

- [flexiv_trainer 源码归档](../../sources/repos/flexiv_trainer.md)（<https://github.com/flexivrobotics/flexiv_trainer>）

- 本轮固定源码、核对范围与边界见上方原始归档。

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [非夕科技 官方组织](https://github.com/flexivrobotics)

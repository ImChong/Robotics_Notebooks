---
type: entity
status: complete
project_id: repo-guanboang-poloman
updated: '2026-12-10'
tags:
- repo
- github
summary: guanboang/PoloMan 的独立仓库级详情；基于 Pololu 3Pi+ 机器人内置 LIS3MDL 三轴磁力计实现磁性物体探测与一维定距跟随的 Arduino 固件与 MATLAB 实验分析仓库。
code: https://github.com/guanboang/PoloMan
repository_owner: guanboang
original:
- ../../sources/repos/repo-guanboang-poloman.md
sources:
- ../../sources/repos/repo-guanboang-poloman.md
related:
- ../methods/engineering-simulation-workflow.md
- ../methods/ai-benchmark-evaluation.md
---

# PoloMan 仓库详情 | guanboang/PoloMan

## 一句话定义

`guanboang/PoloMan` 是基于 Pololu 3Pi+ 轮式机器人内置 LIS3MDL 三轴磁力计的磁感应定距跟随实验项目，包含 Arduino 控制固件、电机驱动封装与 MATLAB 数据分析脚本。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PWM | Pulse Width Modulation | `motors.h` 中用于控制左右轮电机转速的脉宽调制信号（引脚 10 与 9） |
| I2C | Inter-Integrated Circuit | 通过 Arduino `Wire` 库读取 LIS3MDL 磁力计数据的串行总线 |
| PID | Proportional-Integral-Derivative | README 中规划的闭环控制框架（当前源码实现为比例项控制） |
| LED | Light-Emitting Diode | 板上指示灯（引脚 13 与 17），用于标记初始化完成与磁目标锁定状态 |

## 为什么重要

在视觉受限或近场物理交互场景中，利用低成本板载磁力计感知周围铁磁物体或磁体并实现非接触距离保持，是一类有趣的轻量级近场传感控制课题。该仓库完整保存了从静态磁敏范围标定、3Pi+ 差速底盘闭环跟随代码到 MATLAB 对比绘图脚本的课程/研究原型记录。

## 核心机制与资料入口

- **硬件与控制逻辑（`MagChallenge/MagChallenge.ino`、`MagChallenge/motors.h`）**：
  - `Motors_c` 类控制左右电机 PWM 引脚（`L_PWM_PIN=10`、`R_PWM_PIN=9`）与方向引脚（`L_DIR_PIN=16`、`R_DIR_PIN=15`），内建死区补偿（10–14 区间钳位到 14）与最大幅值限制（20）。
  - `setup()` 阶段初始化 `Wire`、`LIS3MDL` 与电机，连续读取 50 组 X/Y/Z 轴磁场并乘以系数 `0.00092` 计算环境基线均值 `sum_x`/`sum_y`/`sum_z`。
  - `loop()` 阶段连续采集磁场增量 `change_x = sum_x - x`；当 `change_x > 0.4` 时判定捕获磁性目标（置位 `get_mag = 1` 并记录目标参考值 `motoset`），随后以比例反馈 `moto_speed = (motoset - moto_now) * 2.5` 驱动双轮同步前后移动以维持相对距离。
- **采集与离线分析（`Data collection/MagTest.ino`、`MatlabCode/*.m`）**：提供磁敏测试固件与 `Following.m`、`ComparisonExperiment.m`、`ParallelExperiment.m`、`PerpendicularExperiment.m` 四个 MATLAB 实验可视化脚本。

### 项目流程

```mermaid
flowchart LR
    Calib["上电采样 50 组 LIS3MDL 基准均值"] -->|"loop() 检测 change_x > 0.4"| Lock["锁定磁性目标与参考偏移 motoset"]
    Lock -->|"比例反馈 moto_speed = (motoset - moto_now) * 2.5"| Motor["Motors_c.setMottors() 差速底盘前后随动"]
    Motor -->|"实验数据"| Matlab["MatlabCode/*.m 绘制距离跟随与误差曲线"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Boot as "Arduino Runtime (MagChallenge.ino)"
    participant Mag as "LIS3MDL (I2C)"
    participant Mot as "Motors_c (motors.h)"

    Boot->>Mag: setup() 调用 Wire.begin() 与 mag.init()
    Boot->>Mot: motor.initialise() 初始化 PWM 与方向引脚为 0
    loop 采样 50 次基线校准
        Boot->>Mag: mag.read() 读取两组样本取平均
        Mag-->>Boot: 返回原始磁力计向量 (mx, my, mz)
    end
    Boot->>Boot: 计算环境均值 sum_x, sum_y, sum_z
    loop 实时闭环控制 loop()
        Boot->>Mag: mag.read() 采样当前磁场 x
        Boot->>Boot: 若 get_mag==0 且 sum_x - x > 0.4 则锁定目标并记录 motoset
        alt 已锁定目标 (get_mag == 1)
            Boot->>Boot: 计算 moto_speed = (motoset - moto_now) * 2.5 并做 [-50, 50] 限幅切断
            Boot->>Mot: motor.setMottors(moto_speed, moto_speed) 输出 PWM
        end
    end
```

*图依据：`MagChallenge/MagChallenge.ino` 与 `MagChallenge/motors.h`。*

## 工程实践

- **源码注释与实现细节差异**：`Readme.md` 中描述为 PID 控制，但核对的 `MagChallenge.ino` 实际仅实现了纯比例控制，且 `motors.h` 在 `PWM > 20` 或 `< -20` 时强制截断至 `20`（低速安全限幅），调参时需以源码为准。
- **环境磁场敏感性**：该方案依赖上电静止时的局部背景磁场基线 `sum_x`，机器人转向或环境存在大电流/铁磁家具时背景磁通会变化，从而影响一维定距稳定性。
- **MATLAB 数据硬编码**：`MatlabCode/Following.m` 等脚本内直接硬编码了实测位移数组用于作图，复用时需替换为新的串口日志数据。

## 局限

- 本页基于固定提交 `d50789dd4f13` 的源码与 README 静态核对，未在 Pololu 3Pi+ 实体硬件上编译烧录 `.ino` 固件，也未运行 MATLAB 脚本。
- 仓库采用 MIT 许可证，但硬件引脚定义与 `LIS3MDL` 库接口绑定 Pololu 3Pi+ 特定板级硬件。

## 关联页面

- [engineering-simulation-workflow](../methods/engineering-simulation-workflow.md)
- [ai-benchmark-evaluation](../methods/ai-benchmark-evaluation.md)

## 参考来源

- [上游 GitHub](https://github.com/guanboang/PoloMan)
- [核对的 README](https://github.com/guanboang/PoloMan/blob/d50789dd4f1326f12bf651b6d84fdb868569b2e7/Readme.md)
- [MagChallenge.ino](https://github.com/guanboang/PoloMan/blob/d50789dd4f1326f12bf651b6d84fdb868569b2e7/MagChallenge/MagChallenge.ino)
- [motors.h](https://github.com/guanboang/PoloMan/blob/d50789dd4f1326f12bf651b6d84fdb868569b2e7/MagChallenge/motors.h)
- [Following.m](https://github.com/guanboang/PoloMan/blob/d50789dd4f1326f12bf651b6d84fdb868569b2e7/MatlabCode/Following.m)
- [档案与版本信息](../../sources/repos/repo-guanboang-poloman.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

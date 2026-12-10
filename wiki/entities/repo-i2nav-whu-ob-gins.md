---
type: entity
status: complete
project_id: repo-i2nav-whu-ob-gins
updated: '2026-12-10'
tags:
- repo
- github
summary: i2Nav-WHU/OB_GINS 的独立仓库级详情；梳理基于 Ceres 滑动窗口优化的 GNSS/INS/ODO 组合导航架构、地球自转预积分模型及 GPL-3.0 源码边界。
code: https://github.com/i2Nav-WHU/OB_GINS
repository_owner: i2Nav-WHU
original:
- ../../sources/repos/repo-i2nav-whu-ob-gins.md
sources:
- ../../sources/repos/repo-i2nav-whu-ob-gins.md
related:
- ../methods/robot-state-estimation-workflow.md
- ../methods/lidar-odometry-fusion.md
---

# OB_GINS 仓库详情 | i2Nav-WHU/OB_GINS

## 一句话定义

`i2Nav-WHU/OB_GINS` 是武汉大学 i2Nav 实验室开源的基于滑动窗口非线性优化的 GNSS/INS（含可选里程计）组合导航系统。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| GINS | GNSS/INS Integrated Navigation System | 全球导航卫星系统与惯性导航系统组合定位框架 |
| IMU | Inertial Measurement Unit | 惯性测量单元，仓内实现支持 MEMS 级零偏与随机游走建模 |
| ODO | Odometer | 车轮里程计，可与 IMU 联合构建 `PreintegrationEarthOdo` 等预积分因子 |
| NED | North-East-Down | 北东地局部参考坐标系，配置文件 `initvel` 等参数采用该坐标定义 |

## 为什么重要

传统 GNSS/INS 组合导航工程多以扩展卡尔曼滤波（EKF）为主，而在融合视觉/激光 SLAM 的多源因子图体系中，需要高精度的 IMU 预积分与地球自转补偿建模。OB_GINS 参考 VINS-Fusion 架构面向测量学与导航工程需求，提供了包含地球自转补偿与里程计融合的抽象预积分基类、滑动窗口边缘化（Marginalization）及 GNSS 卡方抗差示例，是研究因子图组合导航的清晰 C++ 参考实现。

## 核心机制与资料入口

仓库默认分支为 `main`，采用 C++17 与 CMake 构建单可执行文件 `bin/ob_gins`（依赖 Eigen3、yaml-cpp、Ceres Solver 2.0.0/2.1.0 及内置 `abseil-cpp`）：

1. **抽象 IMU 预积分体系（`src/preintegration/`）**：
   - 通过 `Preintegration::getOptions(isuseodo, isearth)` 按配置组合四种实现：普通 IMU 预积分（`preintegration_normal`）、普通 IMU/ODO 预积分（`preintegration_odo`）、顾及地球自转补偿的精细 IMU 预积分（`preintegration_earth`）及精细 IMU/ODO 预积分（`preintegration_earth_odo`）。
   - 主循环按 `INTEGRATION_LENGTH = 1.0` 秒推进节点，遇到跨越整秒的 IMU 历元时通过 `isNeedInterpolation` 与 `imuInterpolation` 执行线性内插对齐。
2. **Ceres 滑动窗口因子图优化（`src/ob_gins.cc`、`src/factors/`）**：
   - 状态参数块拆分为姿态/位置 `pose`（挂载流形 `PoseManifold`）与速度/零偏/里程计比例因子等 `mix` 参数块。
   - 残差因子包括 `GnssFactor`（含天线杆臂 `antlever` 补偿与 `HuberLoss(1.0)`）、`PreintegrationFactor`、`ImuErrorFactor` 以及上一时刻边缘化保留的 `MarginalizationFactor`。
   - 求解采用 Levenberg-Marquardt + `SPARSE_NORMAL_CHOLESKY`（先迭代 `num_iterations / 4`；若开启 `is_outlier_culling`，则用自由度 3、阈值 `7.815` 的卡方检验对疑似 GNSS 粗差按 `sqrt(chi2 / 7.815)` 重加权并移除核函数再求解剩余 `3/4` 迭代）。
3. **边缘化与数据 I/O（`src/fileio/`、`dataset/`）**：
   - 当预积分段数达到 `windows` 窗口长度（默认 `30`）时，构建 `MarginalizationInfo` 边缘化最老状态块与对应因子，随后滑动窗口前移并输出 `OB_GINS_TXT.nav` 与 `OB_GINS_IMU_ERR.bin`。

### 项目流程

```mermaid
flowchart LR
    A["YAML 配置 (config/ob_gins.yaml)"] --> B["加载 GNSS 与 IMU 数据文件 (GnssFileLoader / ImuFileLoader)"]
    B --> C["1s 整秒对齐与 IMU 预积分 (Normal / Earth / ODO)"]
    C --> D["Ceres 滑窗求解 (GnssFactor + Preintegration + ImuError + Prior)"]
    D --> E["可选卡方粗差重加权 (chi2 > 7.815)"]
    E --> F["窗口满后执行 Marginalization 并输出 .nav / .bin"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "./bin/ob_gins (src/ob_gins.cc)"
    participant IO as "GnssFileLoader / ImuFileLoader"
    participant Preint as "Preintegration (createPreintegration)"
    participant Ceres as "ceres::Problem / Solver"
    participant Marg as "MarginalizationInfo"
    participant Saver as "FileSaver (.nav / .bin)"

    CLI->>IO: YAML::LoadFile(argv[1]) 并对齐 starttime
    CLI->>Preint: createPreintegration(parameters, imu_pre, state_curr)
    loop 逐条读取 IMU 直至 endtime / EOF
        CLI->>Preint: addNewImu(imu_cur)
        alt 跨越整秒积分节点 sow
            CLI->>IO: 匹配整秒 GNSS 并可选模拟中断/阈值剔除
            CLI->>Preint: imuInterpolation() 对齐整秒边界
            CLI->>Ceres: AddParameterBlock(pose, mix) 与 4 类残差因子
            CLI->>Ceres: solver.Solve() (1/4 迭代) -> 可选 chi2 重加权 -> 再求解 (3/4)
            alt 窗口已满 (size == windows)
                CLI->>Marg: marginalize() 边缘化首帧状态并更新 prior
            end
            CLI->>Saver: writeNavResult() 写入 OB_GINS_TXT.nav 与 IMU_ERR.bin
            CLI->>Preint: 新建下一秒 Preintegration 对象
        end
    end
```

> 图依据：`CMakeLists.txt`、`config/ob_gins.yaml` 与 `src/ob_gins.cc` 源码。

## 工程实践

- **依赖版本敏感**：README 明确要求 `gcc >= 8.0`（或 `clang >= 6.0`）、**Ceres Solver 2.0.0 或 2.1.0** 及 **Eigen 3.3.7~3.3.9**（因用到 Ceres `Manifold` 等接口，过高或过低版本可能编译失败）。
- **传感器安装与坐标系参数**：在 `config/ob_gins.yaml` 中需准确配置 `antlever`（天线杆臂，IMU 前右下坐标）、`odolever`、`bodyangle`（IMU 到载体安装角）以及 `imumodel` 噪声参数（ARW、VRW、零偏标准差与相关时间），并保持 `imudatalen`（7/8/9 列）与文件列数一致。
- **许可与商用约束**：仓库以 **GPL-3.0** 开源；README 同时提示商业用途须联系维护方授权。

## 局限

本文档是对上游提交 `e96c69ae84` 的静态源码与配置文件核对，并非本地编译或导航精度测试报告。未实际安装 Ceres 2.0/2.1 编译 `./bin/ob_gins`，也未在 `dataset/` 演示数据或 `awesome-gins-datasets` 上运行对比滤波/优化精度；同时源码对 `is_outlier_culling` 段落标注了 `TODO: Just a example, you need remodify`，工程应用时需自行完善抗差逻辑。

## 关联页面

- [robot-state-estimation-workflow](../methods/robot-state-estimation-workflow.md)
- [lidar-odometry-fusion](../methods/lidar-odometry-fusion.md)

## 参考来源

- [上游 GitHub](https://github.com/i2Nav-WHU/OB_GINS)
- [核对的 README](https://github.com/i2Nav-WHU/OB_GINS/blob/e96c69ae84d09f0e8c1c69bdd9323eaec020db86/README.md)
- [主程序源码 ob_gins.cc](https://github.com/i2Nav-WHU/OB_GINS/blob/e96c69ae84d09f0e8c1c69bdd9323eaec020db86/src/ob_gins.cc)
- [参数模板 ob_gins.yaml](https://github.com/i2Nav-WHU/OB_GINS/blob/e96c69ae84d09f0e8c1c69bdd9323eaec020db86/config/ob_gins.yaml)
- [构建脚本 CMakeLists.txt](https://github.com/i2Nav-WHU/OB_GINS/blob/e96c69ae84d09f0e8c1c69bdd9323eaec020db86/CMakeLists.txt)
- [档案与版本信息](../../sources/repos/repo-i2nav-whu-ob-gins.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)

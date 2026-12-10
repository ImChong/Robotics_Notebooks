# google-deepmind/mujoco_mpc：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/google-deepmind/mujoco_mpc
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交下的 `README.md`、`LICENSE`、`CMakeLists.txt`、`python/setup.py`、`mjpc/main.cc`、`mjpc/app.h`、`mjpc/app.cc`、`mjpc/agent.cc`、`mjpc/estimators/estimator.h`、`mjpc/planners/cross_entropy/planner.cc` 与 `mjpc/planners/gradient/planner.h`。
- **通读：** 已完成
- **核对的提交：** `ff572a21e7c2bf9fda62e1862a758da7e9a8719b`
- **README：** https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/README.md
- **维护方短描述：** Real-time behaviour synthesis with MuJoCo, using Predictive Control
- **文档段落：** 入门指引、引用信息
- **核对结论：** 该仓库为 Google DeepMind 开源的实时模型预测控制（MJPC）交互式应用与研发框架，基于 MuJoCo 物理引擎实现打靶法规划（含 iLQG、梯度下降、交叉熵与 Predictive Sampling 无导数采样规划）及配套状态估计器（GroundTruth、Kalman、Unscented、Batch）。C++ 主程序从 `mjpc/main.cc` 解析 `--task` 参数并进入 `mjpc::StartApp`，内部由 `mjpc::Agent` 统一协调 MuJoCo 模型、多线程规划器回滚（`ThreadPool`）、控制器回调（`ActionFromPolicy`）与估计器更新，同时提供可选 gRPC 服务与 `python/setup.py` Python 绑定。仓库采用 Apache-2.0 协议，明确声明为研究原型而非官方支持的商业产品；本次仅完成静态代码与构建配置核对，未进行 CMake 编译、GUI 启动或 Python 测试验证。
- [CMakeLists.txt](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/CMakeLists.txt)
- [mjpc/main.cc](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/main.cc)
- [mjpc/app.cc](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/app.cc)
- [mjpc/agent.cc](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/agent.cc)

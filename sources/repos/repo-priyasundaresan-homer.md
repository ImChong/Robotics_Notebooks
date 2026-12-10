# priyasundaresan/homer：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/priyasundaresan/homer
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `672aed17cade3c330cb9a5c78dddcb0589c462d3` 下的 `README.md`、`SIM.md`、`REAL.md`、`pyproject.toml`、`scripts/train_waypoint.py`、`scripts/train_dense.py`、`scripts/eval_hybrid.py`、`scripts/eval_hybrid_real.py`、`scripts/eval_hybrid_cond_real.py`、`scripts/eval_dense.py` 与 `scripts/eval_waypoint.py`。
- **通读：** 已完成
- **核对的提交：** `672aed17cade3c330cb9a5c78dddcb0589c462d3`
- **README：** https://github.com/priyasundaresan/homer/blob/672aed17cade3c330cb9a5c78dddcb0589c462d3/README.md
- **核对结论：** 该仓库为《HoMeR: Hybrid Whole-Body Policies for Mobile Robots》的官方代码库，面向移动机械臂操作（仿真基于 MuJoCo 与 TidyBot++ MJCF 资产，真机依托 TidyBot++ 平台与 NUC arm/base 服务），将全身控制（WBC）动作空间与「关键位姿（`WaypointTransformer`）+ 稠密轨迹（`DiffusionPolicy`）」混合动作表示结合。训练入口为 `scripts/train_waypoint.py` 与 `scripts/train_dense.py`（使用 `pyrallis` 加载 `cfgs/` 配置），评测入口为 `scripts/eval_hybrid.py`（及真机版 `eval_hybrid_real.py` / 条件指代版 `eval_hybrid_cond_real.py`），并在仿真与真机采集阶段配套 `interactive_scripts/` 与 `dataset_utils/annotate_modes.py`、`annotate_salient_points.py`。仓库根目录未附带 `LICENSE` 文件，且根目录 `pyproject.toml` 残留了上游 IK 库 `mink` 的元数据（实际环境通过 `SIM.md` 中的 `linux_env.yml`/`mac_env.yml` 创建）；本次核对为静态源码审查，未执行仿真或真机评测。
- [README.md](https://github.com/priyasundaresan/homer/blob/672aed17cade3c330cb9a5c78dddcb0589c462d3/README.md)
- [SIM.md](https://github.com/priyasundaresan/homer/blob/672aed17cade3c330cb9a5c78dddcb0589c462d3/SIM.md)
- [scripts/train_waypoint.py](https://github.com/priyasundaresan/homer/blob/672aed17cade3c330cb9a5c78dddcb0589c462d3/scripts/train_waypoint.py)
- [scripts/eval_hybrid.py](https://github.com/priyasundaresan/homer/blob/672aed17cade3c330cb9a5c78dddcb0589c462d3/scripts/eval_hybrid.py)

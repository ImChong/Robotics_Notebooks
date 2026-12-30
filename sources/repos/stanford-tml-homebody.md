# Stanford-TML/homebody
- **核对范围：** 2026-12-30 核查官方固定提交 1e4e649178d15d24ddae5fdd6ecdf4b69773dbf0、递归文件树、README 与 architecture 全文、技能 registry/contract、Robot 接口、session/real、REAL2SIM runner、默认配置及核心源码 AST。前次 2026-11-06 入口核对保留。
- **通读：** 已完成


> 来源归档；2026-11-06 核查官方 README、`pyproject.toml`、`src/homebody/__main__.py` 和 `guides/architecture.md`。

- **项目页：** <https://tml.stanford.edu/homebody/>
- **仓库：** <https://github.com/Stanford-TML/homebody>
- **论文：** <https://arxiv.org/abs/2612.36163>（[原文归档](../papers/homebody_arxiv_2612_36163.md)）
- **版本：** [1e4e649178d15d24ddae5fdd6ecdf4b69773dbf0](https://github.com/Stanford-TML/homebody/tree/1e4e649178d15d24ddae5fdd6ecdf4b69773dbf0)，2026-12-23 更新引用
- **许可：** Apache-2.0；第三方组件遵循各自许可。
- **开放状态：** README 标注 SIM（10 月 5 日）、REAL2SIM（10 月 16 日）和 REAL（10 月 26 日）均已发布。REAL 需额外安装依赖及下载追踪权重。

## 官方运行入口

- `homebody --env src_kitchen --model astra`：MuJoCo 仿真与交互控制台。`pyproject.toml` 将命令映射至 `homebody.__main__:main`；`run` 创建 `MujocoBackend`、provider 与 `Session`。
- `homebody real2sim explore` 和 `homebody real2sim reconstruct`：探索记录与场景重建。
- `homebody run --backend real --real-config ... --memory ...`：连接已配置的真机服务，使用 `RealG1Backend`。
- 官方注明开源版采用 vanilla SuperOdometry，演示使用定位更强的内部版本，重建与真机结果可能不同。

## 关联

- [项目页归档](../sites/tml-stanford-homebody.md)
- [项目来源](../papers/homebody_tml_stanford_2026.md)
- [HomeBody 实体](../../wiki/entities/paper-homebody.md)

## 2026-12-30 复查

- `SKILLS = ("navigate", "pick", "place")`，REAL 替换 navigate、按需增加 remember/recall。探索的 LIVE_SKILLS 与任务 registry 不同。论文五技能中的抽屉开/取未在任务默认 registry 注册。
- `Robot` 协议 epoch/time/快照/测量和五指令：底盘速度、7关节单臂目标、手开合、advance、stop；旧 epoch 拒绝。Runner 的 prepare/execute 与 Context 隔离本体，结果码触发上层重规划。
- `assets/models/` 含 amo_jit.pt (17,819,339 bytes)、adapter_jit.pt (1,661,974 bytes)、adapter_norm_stats.pt (1,996 bytes)，依赖 AMO 及外部 SAM2.1 等组件，文件元数据已核对，未下载运行。唯一当前公开场景 src_kitchen；未找到论文25任务20场景完整包。README 的 Fable 为5.1，论文5.2。
- 实际 CPU 静态验证：远端固定版本 15 个 Python 文件 AST 解析成功，验证默认3技能和 memory 两名称，Physics 1ms/250Hz/50Hz，即4×5 抽帧关系；非仿真 rollout 或真机验证。
- REAL 控制台无登录，默认仅 localhost；官方说明任务停止/结束仍保持站立，不等于停掉电机策略；使用前按官方 supervised qualification，不将 demo 当作安全认证。

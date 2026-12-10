# MobileRUA 官方实现核查

- **代码：** <https://github.com/kaname-madoka18/MobileRUA>
- **核查版本：** [2032d6f](https://github.com/kaname-madoka18/MobileRUA/tree/2032d6ffc6e2a29ed59de3e0ade7b83d275e0ad7)
- **许可：** 仓库 MIT；第三方依赖、仿真场景、资产另见仓库通知和上游许可。
- **核对范围：** README、B1K CLI 与 runner、仿真 worker、B1K 快照/命令提交、轨迹重放入口和 RAB 会话入口。系静态核查，未运行在线模型、GPU 仿真或真机。
- **通读：** 已完成

## 运行入口与证据

1. B1K 的 `mobilerua.runtime.b1k.cli` 负责 `prepare`、`run`、`collect`；runner 先启动仿真 worker，再在观测边界执行 `drive_job`。
2. `drive_job` 用 `snapshot_boundary` 保存绑定当前回合的观测，调用 `agent.decide`；校验原语并检查观测仍是当前版本后才交给 worker，执行结果及后续观测返回下一轮。上下文控制不进入物理原语入口。
3. `scripts/evaluation/b1k/reproduce.py` 可冻结源码并重放已记录的原语；重放不调用在线模型重新决策，也不等于独立复现论文总榜成绩。
4. RAB 是独立运行链，`mobilerua.runtime.rab.cli` 通过 `Session` 对接 Controller/Executor；不可假设两个仿真器共享相机、动作维度或频率。

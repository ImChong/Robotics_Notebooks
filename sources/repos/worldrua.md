# WURO-AI/WorldRUA 官方代码

- **仓库：** <https://github.com/WURO-AI/WorldRUA>
- **固定提交：** <https://github.com/WURO-AI/WorldRUA/tree/d22db312b518f69ca1be5a09ffdde1f2ad89faa3>
- **论文：** <https://arxiv.org/abs/2612.38306>
- **项目页：** <https://wuro-ai.github.io/WorldRUA/>
- **许可证：** WorldRUA 原创 Apache-2.0；必需的 cuRobo v0.7.8 为 NVIDIA 非商业研究/评估许可（不是新版 Apache-2.0），派生 Panda 配置维持该许可；可选 GraspGen 同样非商业；RoboTwin 派生配置 MIT，其他数据、基座模型与服务分别遵守条款。
- **核对范围：** 固定提交树清单、README、INSTALL、THIRD_PARTY_NOTICES、docs/ARCHITECTURE，及实际 rsr/runtime/program.py、rsr/motion/judge.py、rsr/platforms/__init__.py、rsr/runtime/steps.py、rsr/base/policy.py、docs/SETTINGS.md。部分其他源文件抓取失败；未试跑上游依赖、模型、真实硬件。
- **通读：** 已完成

## 真实运行入口与区别

- 文档：runner/run_episode.py 启动 daemon 与隔离的 agent 工作目录；CLI 的 look 融合 RGB-D，run 提交脚本；不带 commit 只预演。run_program 使用 snapshot、Ctx(twin)、执行编译后的脚本、finally restore；根据 trace 找首个非 FEASIBLE，标明 look 之后的 forecast；遇 look 前不可行/错误或 horizon=0，整个执行被阻止；否则进入 Ctx(real)，再次运行同程序并返回 trace、执行与规划耗时。
- judge_motion 分别检查手臂与负载、负载才附加持物误差；h<PEN 失败，h<ρ 不确定，可依据局部观测细化误差。既有支撑接触、引导接触与 execute_undecided 消融存在例外；不能宣传为任意接触的数学安全证明。缓存的路径须核对 model version、起点和当前碰撞/间隙。
- 默认 DEFAULT_POLICY active_views=True、execute_undecided=False；gate_step 到 horizon 后需新观察才允许再判断，record_step 对 real 的 UNDECIDED 停止。公开 policy.py 默认 k=1.0、sigma_robot=1.5mm、PEN=1.5mm、range_percentile=10、query_sigma=combined，与论文 k=2、sigma_robot=0.1mm 及最小观测距离不同。SETTINGS.md 的比较例只改 k、range_percentile=0、query_sigma=entity，其他默认值仍不完全等同于论文；result.json 记录有效参数。
- 公开平台 REGISTRY 只有 robotwin 和 libero。论文 ARX X5 真机演示不等于公开了完整真机适配器。
- 安装：Python 3.10/3.11、torch 2.9.1 CUDA 12.8、warp-lang 1.11.1、cuRobo v0.7.8；必须另装对应基准与资产并配置 local.env，LIBERO-PRO position swap 套件单独生成。可选择 Claude Code 或 Codex CLI；模型授权、计算成本另计。文档给 selfcheck 与 tools/smoke.sh（替身 agent，不是论文评测）。
- README 主表以附录 D 的同模型 OpenRUA 为对照，论文主表 ORA 指标独立。未下载依赖许可证资产或运行 robot command。

- [论文归档](../papers/worldrua_arxiv_2612_38306.md)
- [项目页归档](../sites/worldrua-project.md)
- [实体页](../../wiki/entities/paper-worldrua.md)

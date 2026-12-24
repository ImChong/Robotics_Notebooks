# AuroRUA 官方源码与评测入口

- **代码：** https://github.com/ruili3/auro-rua
- **版本：** [3a022ec9941cdb15661231fe8615948e4a8ea4e0](https://github.com/ruili3/auro-rua/tree/3a022ec9941cdb15661231fe8615948e4a8ea4e0)
- **项目主页：** https://auro-rua.github.io/
- **论文：** https://arxiv.org/abs/2612.31345
- **许可：** Apache-2.0；RPent 衍生 harness 与 CaP-X MIT 服务代码见 THIRD_PARTY_NOTICES.md，外部模型各自许可。
- **核对日期：** 2026-12-24
- **核对范围：** README、LICENSE、THIRD_PARTY_NOTICES、仓库文件清单、eval_node.sh、serve_model.sh、agent/loop.py、tools/toolkit.py、eval/run.py、episode.py、profiles.py、evalset.py、score.py、LIBERO/ManiSkill3 的环境构建入口及工具和 RPC 接口、测试脚本。未逐行审阅所有底层运动与视觉辅助代码，未运行 GPU 服务。
- **通读：** 已完成

## 可复现边界

- 官方 12 月 22 日 release：27B 模型、harness、两类仿真评测。未见完整训练/审核脚本，4B、训练轨迹和 Piper 模型为待发布。
- `scripts/eval_node.sh` 先启动工具服务和模型副本，随后 `python -m aurorua.eval.run` 分发回合；`aurorua.eval.episode` 启动环境服务并构建 Toolkit，AgentLoop 采用 OpenAI-compatible API，每轮把工具文本、PNG 及历史请求一起送入 vLLM。真实动作服务分离，ManiSkill3 无 VLA。
- `aurorua.eval.score` 以 states.json 中 libero_terminated / success_terminated 判定任务成功，不读取代理自报 finish。基础设施错误未计为已完成回合，可重跑；评分分母仍为清单所列总任务。
- Ubuntu 22.04、Python 3.10（ManiSkill3 3.11）、A800/A100 80GB。SAM 3 权重受访问权限控制，π0.5 checkpoint 独立获取。模型 serving 与评测可执行并不证明真机 runtime 已开放。

- [论文归档](../papers/aurorua-arxiv-2612-31345.md)
- [官网归档](../sites/aurorua-project.md)
- [模型归档](../models/aurorua-27b.md)
- [独立详情](../../wiki/entities/paper-aurorua.md)

# Embodied Olympics：源码与开放竞赛协议

- **类型：** repo
- **仓库：** <https://github.com/mll-lab-nu/embodied-olympics>
- **固定提交：** [ed12de56](https://github.com/mll-lab-nu/embodied-olympics/tree/ed12de56dd038062c62c5aa96eb34203c2018286)
- **许可：** [MIT](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/LICENSE)；Sumatra 等第三方组件受各自条款约束，详见 [NOTICE](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/NOTICE)。
- **核对范围：** 官方 README、架构与比赛协议、开放排名参赛入口及 v1.5、轮式足球本地比赛与回放的 Python 调用路径。
- **通读：** 已完成

- [架构](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/docs/ARCHITECTURE.md)分开比赛任务、运行记录与裁判；正式赛证据经独立进程重放。
- [参赛规程](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/docs/ENTERING.md)和[排名协议](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/docs/OPEN_RANKING_PROTOCOL.md)区分配对用程序梯队与正式计分；开放排名最先支持轮式足球。正式每系列七局，每个新系列清空，系列内保留工作区。
- [本地入口](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/tools/play_local.py)加载项目插件和内置玩家后调用 [core.local.play](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/core/local.py)，保存比赛记录和摘要。复赛验证从新进程运行 [core.episode](https://github.com/mll-lab-nu/embodied-olympics/blob/ed12de56dd038062c62c5aa96eb34203c2018286/core/episode.py)，与已记录状态摘要比对，不调用模型。正式参赛还需容器、评测环境和模型访问。
- 核对仅包含原文和静态代码，未执行比赛、未提交榜单成绩。

参见[官方论文核对](../papers/embodied-olympics-2026.md)。

# Embodied Studio: Benchmarking Robot-Use Agents with Agent-Driven Task Generation

- **原文：** [arXiv:2612.33569v1](https://arxiv.org/abs/2612.33569v1) · [全文 HTML](https://arxiv.org/html/2612.33569v1)
- **项目：** https://ys-imtech.github.io/projects/EmbodiedStudio/
- **代码：** https://github.com/YS-IMTech/EmbodiedStudio （MIT，固定提交 01413edf8ba97217ca89795ebc9d0c72c39399ab）
- **核对范围：** 正文 §1–5、表 1–4、图 1–3，补充 §6–8（任务规范、审查、40 任务、评分规则与控制接口、表 5–9、图 4–11），官方项目及仓库文档、CLI eval、runner/eval_env.py 源码。未运行 Isaac Sim 或模型。
- **通读：** 已完成
- **核查日期：** 2026-12-23
- **对应节点：** [Embodied Studio](../../wiki/entities/paper-embodied-studio.md)

## 摘录归纳

- §3、6：task.yaml 定义愿景、资产、控制预算和评分；作者 Agent 编写 Blender/Isaac Sim 场景、机制、reset、控制和 score；两个独立只读 critic 审查外观与任务质量，作者修订，RoboCha-40 另经人工检查。
- §4：40 个仿真任务，四类，各 10；L1/L2/L3 = 6/17/17。10 种 RUA 配置共五家模型，GPT-6.3 Astra 22/40，合作 3/10，精度 7/10；VLA/WAM 仅评 29 个兼容任务且均无完整成功，不等同于微调后的比较。
- §6.3、8：固定版本任务包含 manifest、scene、task.py、score.py、reset 和预算；Runtime 与 Full 执行内容等价，Full 保存可编辑源。物理世界在模型推理时暂停，执行命令才推进；控制频率不等于模型响应。
- 复现入口：embodied-studio eval run 经 cli/main.py、cli/evaluation.py、evaluation/evaluation.py 到 runner/main.py；eval_env.py 更新仿真与 reward manager、记录终止、分数与结果。仅静态核对。

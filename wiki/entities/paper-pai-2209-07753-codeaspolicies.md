---
type: entity
project_id: code-as-policies-220907753
tags: [paper, agentic-robotics, code-as-policy, manipulation, llm, planning, google]
status: complete
updated: 2026-12-05
arxiv: "2209.07753"
project: https://code-as-policies.github.io
code: https://github.com/google-research/google-research/tree/master/code_as_policies
original:
  - ../../sources/papers/code_as_policies_arxiv_2209_07753.md
summary: "Code as Policies（arXiv:2209.07753，Google）：将编码大模型重新用于机器人控制，通过 Hints + Examples 把自然语言指令编译为可调用感知与控制原语的 Python 语言模型程序（LMP），并支持基于 AST 的递归分层函数生成与沙箱执行。"
related:
  - ./paper-saycan.md
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-agent-harness.md
  - ../concepts/llm-robotics-control-interfaces.md
  - ./paper-apple-amp1.md
  - ./paper-voxposer.md
  - ./paper-gap-graph-as-policy.md
  - ./paper-agentic-2603-22435.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../entities/awesome-physical-ai-aichr.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../comparisons/awesome-physical-ai-curated-lists.md
sources:
  - ../../sources/papers/code_as_policies_arxiv_2209_07753.md
  - ../../sources/papers/pai_awesome_2209_07753_code-as-policies.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
  - ../../sources/repos/awesome-agentic-robots-survey-index.md
---

# Code as Policies（语言模型程序控制策略）

**Code as Policies（CaP）**（Jacky Liang et al., Robotics at Google, [arXiv:2209.07753v4](https://arxiv.org/abs/2209.07753), [项目页](https://code-as-policies.github.io), [官方代码](https://github.com/google-research/google-research/tree/master/code_as_policies)）确立了「代码即策略（Code-as-Policy）」与智能体机器人编程范式：不同于仅输出文本动作序列的高层规划器，CaP 让代码生成大模型把自然语言编译为**可直接运行在机器人栈上的 Python 语言模型程序（LMP）**，将控制流、第三方空间几何库与开放词汇感知/控制原语封装在同一可审计接口中。

## 一句话定义

**用代码生成大语言模型将自然语言指令合成为可调用感知 API、控制原语与空间计算库（NumPy/Shapely）的 Python 语言模型程序（LMP），并借助抽象语法树（AST）递归生成未定义子函数，在沙箱中直接执行机器人反馈与任务策略。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CaP | Code as Policies | 本文核心范式：以 LLM 生成可执行机器人控制程序 |
| LMP | Language Model Program | 由语言模型生成并在受控作用域执行的 Python 程序单元 |
| AST | Abstract Syntax Tree | Python 抽象语法树，用于解析未定义函数并触发递归补全 |
| LLM | Large Language Model | 预训练编码大模型（论文实验主用 `code-davinci-002`） |
| VLM | Vision-Language Model | 开放词汇检测/分割前端（真机实验使用 ViLD 与 MDETR） |
| VLA | Vision-Language-Action | 端到端视觉–语言–动作策略，与可编程原语路线形成对照 |

## 为什么重要

1. **把大模型从「纯文本序列规划」推进到「可编程反馈控制」：** [SayCan](paper-saycan.md) 等早期方案只能从固定离散技能词表中逐步选词；CaP 允许策略在代码里表达 `if/else`、`for/while` 感知-动作循环与精确数值坐标运算（如「移动更快」「偏左 5 cm」「沿对角线排列」）。
2. **揭示代码推理相对自然语言推理的结构性优势：** 在空间选物与精确插值基准上（Table IV），LMP 代码方式准确率达 **98%**，显著高于纯自然语言 **35%** 与 Chain-of-Thought **58%**——把几何运算交给 NumPy/Shapely 比让大模型心算坐标更可靠。
3. **奠定后续 Agentic Robotics 编程主线：** 本文提出的 **Hints + Examples 提示、递归分层函数生成、AST 解析、`exec_safe` 白名单沙箱** 成为后续 ReKep、VoxPoser、[Apple AMP1](paper-apple-amp1.md)、[GaP](paper-gap-graph-as-policy.md) 与 [CaP-X](paper-agentic-2603-22435.md) 等可编程智能体系统的共同起点。

## 核心信息

| 字段 | 内容 |
|---|---|
| **机构** | Robotics at Google |
| **论文** | [arXiv:2209.07753v4](https://arxiv.org/abs/2209.07753)（2022-09 预印本，v4 2023-05-25） |
| **项目页** | <https://code-as-policies.github.io> |
| **开源状态** | **部分开源**（公开自包含 Colab Notebooks 含 PyBullet 桌面仿真交互 Demo 与基准复现；真机 UR5e / Everyday Robots 移动操作驱动、ViLD/MDETR 真机栈与 Codex 权重未提供独立部署仓） |
| **默认底座** | OpenAI Codex `code-davinci-002`（`temperature=0` 贪心解码） |

## 流程总览

```mermaid
flowchart TD
    I["自然语言指令（注释形式）<br/>可来自用户或上层 LMP"] --> PR["Prompt 构造<br/>Hints（import 与变量类型提示）+ Examples + 会话历史"]
    PR --> LLM["编码大模型<br/>（论文实验默认 code-davinci-002, T=0）"]
    LLM --> CODE["生成 Python 策略代码（LMP）<br/>含控制流、NumPy/Shapely 与感知/控制 API"]
    CODE --> AST{"AST 解析：存在未定义函数？"}
    AST -->|"是"| FGEN["调用 LMPFGen 递归生成子函数<br/>并注册进 variable_vars"]
    FGEN --> AST
    AST -->|"否"| SAFE["exec_safe 静态检查与隔离<br/>禁用 import / __ / exec / eval"]
    SAFE --> EXEC["exec 执行：globals 注入白名单 API<br/>locals 收集新函数与 ret_val"]
    EXEC <--> API["感知 API（ViLD / MDETR / 仿真状态）<br/>控制原语（put_first_on_second / goto_pos / draw）"]
    API --> ROB["仿真或真机执行"]
```

图依据：论文 §III Method（§III-A 至 §III-C）与 `Interactive_Demo.ipynb` 中 `LMP` / `LMPFGen` 实现。

## 核心原理

1. **Hints 与 Examples 的接口契约（§III-A）：**
   - **Hints** 通过 `from utils import ...` 与变量命名约定（如 `pts_np` 表示 NumPy 数组、`_xyxy` 表示框坐标）把一方机器人 API 与三方数学/几何库暴露给大模型，避免模型幻觉不存在的接口或错误数据结构。
   - **Examples** 以 `# 注释指令` + 对应 Python 代码的 few-shot 形式演示编程惯例；通过追加历史指令–代码片段形成 **LMP Session**，支持「undo that」等上下文指代。
2. **深度优先分层代码生成（§III-C）：**
   - 当主 LMP 写出「尚未实现的辅助函数」时，系统不要求一次性把所有细节压扁进单段长代码，而是通过 AST（`FunctionParser`）提取未定义函数签名，交给专职的 `LMPFGen` 递归编写子函数体后再重绑父作用域。
   - 实验证明这种「先搭控制流草图、再分层填空」的策略显著提升了长代码/多层嵌套指令（Productivity）成功率，并让通用编程基准 HumanEval P@1 从 36.6% 提升至 **39.8%**（Table II / V）。
3. **感知–动作闭环与反应式控制（§III-D & Appendix F）：**
   - CaP 不改变底层伺服结构，而是在 `while` 循环中高频/周期查询 `get_obj_pos`、`is_obj_visible` 等感知 API 并动态计算下一目标点；Appendix F 同时展示了生成 CartPole PD 律与末端阻抗控制公式 $ \tau = J^\top (K_x e + D_x \dot{e}) $ 的能力（无重力/科氏力补偿且不支持执行期自动调参）。

## 实验与评测

### 1. 代码生成与空间推理（Table I, II, IV, V）

| 基准 | 对比设置 | 代表结果 |
|---|---|---|
| **RoboCodeGen**（37 题） | `code-davinci-002`：Hierarchical vs Flat | **95%** vs 81%（GPT-3 175B：84% vs 68%；6.7B：5% vs 3%） |
| **HumanEval**（164 题） | `code-davinci-002`：Hier CodeGen vs Flat+Prompts vs Flat No-Prompt | P@1 **39.8%** vs 36.6% vs 34.9%（Greedy **53.0%** vs 50.6% vs 45.7%） |
| **空间选物与选点**（28 + 23 题） | LMP（代码）vs Natural Language CoT vs Vanilla | 总准确率 **98%**（96% / 100%）vs 58%（68% / 48%）vs 35%（39% / 30%） |

### 2. PyBullet 桌面操作定量评测（Table III，14 类模板任务 × 每任务 50 次）

| 泛化划分 | 任务族 | CLIPort（30k 示范，oracle 停机） | NL Planner（纯自然语言 LLM） | CaP（Ours，few-shot LMP） |
|---|---|---|---|---|
| **SA / SI**（已见属性/已见指令） | Long-Horizon / Spatial-Geometric | 78.80% / **97.33%** | 86.40% / N/A | **97.20%** / 89.30% |
| **UA / SI**（未见属性/已见指令） | Long-Horizon / Spatial-Geometric | 36.80% / 0.00% | 88.00% / N/A | **97.60%** / **73.33%** |
| **UA / UI**（未见属性/未见指令） | Long-Horizon / Spatial-Geometric | 0.00% / 0.01% | 64.00% / N/A | **80.00%** / **62.00%** |

真机实验覆盖 UR5e 白板绘图/擦除（语音交互 + MDETR）、UR5e 桌面吸盘拾放与问答、Everyday Robots 移动厨房巡检与分类拾放（ViLD + 7-DoF 臂）；**论文明确指出定量统计仅限仿真桌面评测，真机部分为定性指令展示。**

## 源码运行时序图

官方仓 `google-research/google-research/tree/master/code_as_policies` 的桌面交互运行主链见 `Interactive_Demo.ipynb`（下图标注真实类/函数名，静态阅读、未连接 OpenAI 旧版 `code-davinci-002` 端点实跑）：

```mermaid
sequenceDiagram
    autonumber
    participant User as Interactive_Demo.ipynb<br/>setup_LMP / 主调用
    participant UI as LMP("tabletop_ui")
    participant LLM as OpenAI Completion API
    participant FG as LMPFGen / FunctionParser
    participant Safe as exec_safe()
    participant Wrap as LMP_wrapper
    participant Env as PickPlaceEnv / Robotiq2F85
    User->>Wrap: setup_LMP(env, cfg_tabletop) 注入感知/控制白名单
    User->>UI: lmp_tabletop_ui(user_input, context="objects = ...")
    UI->>UI: build_prompt() 替换 {variable_vars_imports} 与拼接历史
    UI->>LLM: Completion.create(prompt, stop, T=0)
    LLM-->>UI: 返回 Python 策略代码 code_str
    UI->>FG: create_new_fs_from_code(code_str)
    FG->>FG: FunctionParser.visit_Call/Assign 扫描未定义函数
    opt 存在未定义函数 f_name
        FG->>LLM: create_f_from_sig() 生成函数体 f_src
        FG->>FG: 递归检查子函数体内嵌套调用
        FG->>Safe: exec_safe(f_src, gvars, lvars) 注册新函数
    end
    UI->>Safe: exec_safe(to_exec, gvars, lvars)
    loop 策略代码运行期调用 API
        Safe->>Wrap: get_obj_pos() / get_bbox() / parse_obj_name()
        Wrap->>Env: 读取仿真物体位姿、RGB-D 或调用低层 LMP
        Safe->>Wrap: put_first_on_second() / goto_pos()
        Wrap->>Env: env.step() / movep() + 夹爪吸合与步进渲染
    end
    Safe-->>UI: 更新 exec_hist 与会话状态（可选返回 ret_val）
```

## 工程实践

1. **用类型后缀与 `from utils import` 约束生成接口：** 在 Hints 中采用 `_np`、`_xyxy` 等命名约定并显式列出 `from utils import fn`（而非 `import utils`），可显著减少 LLM 误猜变量类型或误把函数当模块调用的语法错误（Appendix A）。
2. **最小白名单沙箱与权限隔离：** 执行生成代码前至少拦截 `import`、`__` 与 `exec`/`eval`（如 `exec_safe`），且只向 `globals` 注入经过运动学/碰撞封装的安全原语，不直接开放底层电机力矩或任意 OS 调用。
3. **保持 Prompt Examples 无 bug 且单义：** 同一概念在所有示例中的数据结构必须一致（例如全部统一为 `np.ndarray` 或全部为 `shapely.Point`），否则模型会在两种约定间摇摆导致运行时报错。
4. **把 CaP 视作上层逻辑胶水而非高频伺服：** 生成代码内部应调用稳健的局部抓取/导航/阻抗原语，把连续接触稳定性留给底层控制器，避免在未知失败场景下无验证地无限重试。

## 结论

**Code as Policies 证明了「让大模型写结构化策略代码调用机器人 API」在组合泛化与空间几何推理上远优于离散文本规划，是 Agentic Robotics 代码生成支线的奠基之作。**

1. **代码比自然语言更适合承载控制流与几何计算：** `if/while` 与 NumPy/Shapely 解决了很多纯文本 Planner 无法表达的条件循环与精确坐标插值（Table IV 98% vs 58%）。
2. **分层抽象提升复杂任务生成上限：** 通过 AST 检测未定义函数并递归补全，能生成更深层次、可积累复用的策略逻辑（RoboCodeGen 95% vs 81%）。
3. **能力高度绑定感知/控制原语与模型底座：** CaP 本身不解决检测遮挡、同名实体追踪失败与接触物理误差，且小参数模型无法稳定承载分层代码生成。
4. **从单轮生成走向闭环自修正是下一代演进：** 原版 CaP 缺乏执行后物理验证与自动改写代码闭环，这正是后续 [Agentic Manipulation Policies](../methods/agentic-manipulation-policies.md)（如 AMP1）与 [对照研究](paper-agentic-robotics-controlled-study.md) 重点攻克的方向。

## 与其他工作对比

| 工作 | 核心机制 | 与 Code as Policies 的关系与差异 |
|---|---|---|
| [SayCan](paper-saycan.md) | LLM 对固定离散技能词表打分 × RL 价值函数 | SayCan 只能拼接预训练固定技能序列；CaP 生成含循环、条件与数学计算的可执行 Python 代码，无需为每类空间关系重训技能 |
| [VoxPoser](paper-voxposer.md) | LLM 写代码生成 3D 可组合 affordance/constraint 值图 | 继承 CaP 的代码生成思路，但把输出从「调预定义抓取原语」升级为「合成 3D 体素势场供运动规划求解」 |
| [Apple AMP1](paper-apple-amp1.md) | 前沿模型在持久 Python 环境中写代码、执行并观测纠错 | CaP 主打单轮/会话式零样本代码生成，缺执行后自调试与物理验证循环；AMP1 把读写 SDK、观测与失败修复纳入持久 agentic 循环 |
| [GaP](paper-gap-graph-as-policy.md) | 多 Agent 离线编译类型检查计算图并仿真排练自学习 | 针对 CaP 在长程产线任务上脆弱、缺少类型约束与故障隔离的问题，用有向计算图和 MORSL 技能替代自由 Python 脚本 |
| [CaP-X](paper-agentic-2603-22435.md) | 在统一可复现仿真基准上评测并改进机器人编码 Agent | 直接以 CaP 为名建立标准化编码智能体评测与改进基准，补齐原论文仅在简化 PyBullet 桌面定量评测的空白 |

## 局限与风险

- **无先验正确性与执行后自修复：** 论文 §V 明确指出 CaP 假设用户指令可行且无法预先验证生成代码是否正确；原版实验也因当时模型代码编辑不稳定而未加入执行反馈后自动修 bug 循环。
- **感知瓶颈与物体身份追踪缺失：** 真机效果直接受限于 ViLD/MDETR 的检测准确度与提示词敏感性（如用 `square` 比 `block` 更易检出），且未解决场景内多个相同外观物体的持久 ID 追踪（Appendix I）。
- **开源复现范围受限：** 官方仓公开的 Colab 依赖已下线的 `code-davinci-002` API 接口（改用现代模型需更新客户端与 prompt 适配），真机驱动、标注词表与硬件安全门控并未包含在开源代码中。
- **不得误读为高频实时控制方案：** Appendix F 的 CartPole / 阻抗控制仅证明概念可行性（不含动力学前馈且不能在线调参），实际部署不能让 LLM 在线阻塞 100 Hz 以上伺服环。

## 关联页面

- [SayCan（Do As I Can）](paper-saycan.md) — 同组前作，分层 LLM 概率规划起点
- [Agentic Manipulation Policies：可编程的智能体机器人操作策略](../methods/agentic-manipulation-policies.md) — 从 CaP 演进到多轮观测纠错操作策略的方法总论
- [Robot Agent Harness · 机器人智能体执行框架](../methods/robot-agent-harness.md) — 代码/技能调用的契约与安全门控方法
- [LLM 机器人控制接口](../concepts/llm-robotics-control-interfaces.md) — 离散技能选择、代码生成与参数化接口对照
- [Apple AMP1](paper-apple-amp1.md) · [VoxPoser](paper-voxposer.md) · [CaP-X](paper-agentic-2603-22435.md) · [GaP](paper-gap-graph-as-policy.md)
- [Manipulation](../tasks/manipulation.md) · [VLA](../methods/vla.md)
- [awesome-physical-ai（natnew）](awesome-physical-ai-natnew.md) · [awesome-physical-ai（aichr）](awesome-physical-ai-aichr.md) · [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) · [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)

## 参考来源

- [Code as Policies 论文、项目页与源码全文核对归档](../../sources/papers/code_as_policies_arxiv_2209_07753.md)
- [Awesome Physical AI 策展摘要归档](../../sources/papers/pai_awesome_2209_07753_code-as-policies.md)
- [Awesome Physical AI 目录与技术地图](../../sources/repos/awesome-physical-ai-union-catalog.md) · [natnew](../../sources/repos/awesome-physical-ai-natnew.md) · [aichr](../../sources/repos/awesome-physical-ai-aichr.md)
- [Awesome Agentic Robots 文献索引](../../sources/repos/awesome-agentic-robots-survey-index.md)

## 推荐继续阅读

- [arXiv:2209.07753v4 原文](https://arxiv.org/abs/2209.07753)
- [Code as Policies 官方项目页](https://code-as-policies.github.io)
- [Google Research 官方代码目录 (`code_as_policies`)](https://github.com/google-research/google-research/tree/master/code_as_policies)

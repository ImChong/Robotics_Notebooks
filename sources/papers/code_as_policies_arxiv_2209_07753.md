# Code as Policies: Language Model Programs for Embodied Control

> 原始论文、项目页与官方实现完整核对归档

- **标题：** Code as Policies: Language Model Programs for Embodied Control
- **类型：** paper
- **arXiv：** [2209.07753v4](https://arxiv.org/abs/2209.07753)（2023-05-25 更新，原发表于 ICRA 2023 / 2022-09 预印本）
- **作者与机构：** Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, Andy Zeng（Robotics at Google）
- **项目页：** <https://code-as-policies.github.io>
- **代码：** <https://github.com/google-research/google-research/tree/master/code_as_policies>（**部分开源**：发布自包含 Colab Notebooks 含 PyBullet 桌面仿真交互 Demo 与代码生成基准复现脚本；真机 UR5e/Everyday Robots 硬件驱动、ViLD/MDETR 真机服务栈及 OpenAI `code-davinci-002` 模型权重未在仓内提供）
- **入库日期：** 2026-12-05
- **核对范围：** `2209.07753.txt` 全文（Sec. I–V + Appendix A–M，共 2013 行，含 Table I–VI 与 Fig. 1–7）；官方项目页 <https://code-as-policies.github.io>；官方仓库 <https://github.com/google-research/google-research/tree/master/code_as_policies> 下 `README.md` 与 `Interactive_Demo.ipynb` 源码（`LMP`、`LMPFGen`、`FunctionParser`、`exec_safe`、`LMP_wrapper`、`setup_LMP`、`PickPlaceEnv`、`Robotiq2F85`）
- **通读：** 已完成
- **沉淀到 wiki：** [`wiki/entities/paper-pai-2209-07753-codeaspolicies.md`](../../wiki/entities/paper-pai-2209-07753-codeaspolicies.md)

## 一句话摘要

Code as Policies（CaP）将代码生成大语言模型（LLM）重新用于机器人控制：通过 few-shot Hints（导入感知与控制原语 API）与 Examples（注释指令-Python 代码对），把自然语言指令实时合成为可执行 Python 语言模型程序（LMP），支持控制流、第三方空间计算（NumPy/Shapely）以及基于 AST 检查的递归分层函数生成。

## 核心机制（Sec. III & Appendix A–B）

1. **LMP（Language Model Programs）核心循环：**
   - 输入 prompt 由 **Hints**（`import` 语句与函数名/变量后缀类型提示，如 `_np`、`_xyxy`）与 **Examples**（`# 指令` + 对应 Python 代码块）组成；实验默认使用 OpenAI Codex `code-davinci-002`（`temperature=0` 贪心解码）。
   - 生成的 Python 代码可直接包含序列、条件分支（`if/else`）、循环反馈（`for/while` 轮询开放词汇视觉检测结果）以及第三方库计算（NumPy 坐标变换、Shapely 几何求交/包络），并将模糊语意（如「faster」「a bit to the right」）结合上下文量化为速度或位移数值。
   - **会话保持（session）：** 在 prompt 尾部追加历史指令与代码，支持指代消歧与「undo the last action」等上下文延续指令。
2. **分层代码生成（Hierarchical Code-Gen，Sec. III-C）：**
   - `LMP` 产出代码后，通过 Python AST 解析（`FunctionParser`）识别尚未在作用域中定义的调用或赋值目标；对每个未定义函数调用专门的函数生成实例 `LMPFGen`，按深度优先递归补全子函数定义，并注入全局可见字典 `variable_vars`。
   - 论文把带语义变量名的分层代码生成视作函数式编程形态的 Chain-of-Thought。
3. **沙箱执行边界（Sec. III & `exec_safe`）：**
   - 执行前静态拦截包含 `import`、`__` 双下划线属性及对 `exec` / `eval` 的直接调用（在 `exec_safe` 中把 `exec`、`eval` 替换为无操作占位函数），并通过 `globals` 仅暴露白名单中的第三方几何工具与机器人感知/控制原语 API，`locals` 收集返回值（`ret_val`）及新定义变量/函数。

## 关键实验与指标（Sec. IV & Appendix C–K）

1. **代码生成基准（Table I, II, IV, V）：**
   - **RoboCodeGen（37 道机器人向量/控制/几何/一方 API 题）：** Codex `davinci` 上 Hierarchical **95%** vs Flat **81%**；GPT-3 175B Hierarchical **84%** vs Flat **68%**；GPT-3 6.7B 仅 **5%** vs **3%**（表明存在模型能力门槛与缩放规律；Table I）。
   - **HumanEval（164 题）：** `code-davinci-002` 上 Hierarchical CodeGen 达 **39.8% P@1 / 80.6% P@10 / 95.7% P@100 / 53.0% Greedy**，高于 Flat CodeGen + Flat Prompts（36.6% P@1 / 50.6% Greedy）及 Flat CodeGen + No Prompt（34.9% P@1 / 45.7% Greedy；Table II & V）。
   - **代码 vs 自然语言空间推理基准（28 个选物题 + 23 个 1 cm 容差选点题，Table IV）：** 总体准确率 LMP（代码）**98%**（选物 96% / 选点 100%）> Natural Language CoT **58%**（68% / 48%）> Vanilla **35%**（39% / 30%），因为纯自然语言推理在多步精确数值计算上容易出错。
2. **仿真桌面操作对比评测（14 类模板任务 × 每任务 50 次试验，Table III & VI）：**
   - 相比使用 30k 示范训练的 CLIPort（with oracle termination）与纯自然语言 LLM Planner：
     - **SA/SI（已见属性/已见指令）：** Long-Horizon CaP **97.20%**（CLIPort 78.80%，NL Planner 86.40%）；Spatial-Geometric CaP **89.30%**（CLIPort 97.33%，NL Planner N/A）。
     - **UA/SI（未见属性/已见指令）：** Long-Horizon CaP **97.60%**（CLIPort 36.80%，NL Planner 88.00%）；Spatial-Geometric CaP **73.33%**（CLIPort 0.00%）。
     - **UA/UI（未见属性/未见指令）：** Long-Horizon CaP **80.00%**（CLIPort 0.00%，NL Planner 64.00%）；Spatial-Geometric CaP **62.00%**（CLIPort 0.01%）。
3. **跨平台定性真机演示与玩具反应式控制（Sec. IV-B/C/E & Appendix F–J）：**
   - UR5e + MDETR：白板绘图/擦除、桌面吸盘拾放与场景问答（无定量真机成功率统计，正文 §IV 明确注明定量评测仅限 IV-D 仿真）。
   - Everyday Robots 移动操作（7-DoF 臂 + 移动底盘 + RGB-D + ViLD）：办公室厨房导航巡检与垃圾分类拾放，利用 Python 变量作用域实现短期空间记忆。
   - 反应式控制（Appendix F）：零样本生成 CartPole PD 平衡控制与 PyBullet UR5e 末端阻抗控制 `tau = J^T (K_x e + D_x e_dot)`（不含重力/科氏力补偿，且不支持运行时根据执行反馈调参）。

## 官方代码架构核对（`code_as_policies/Interactive_Demo.ipynb`）

- 仓库提供 7 个自包含 Colab notebooks（`LMP Examples.ipynb`、`Interactive_Demo.ipynb`、4 个 Experiment notebooks、以及 `coc_demo.ipynb` / `lmpc_demo.ipynb`）。
- 在 `Interactive_Demo.ipynb` 中：`setup_LMP(env, cfg_tabletop)` 构建 `LMP_wrapper(env, cfg_tabletop)` 封装 PyBullet `PickPlaceEnv` 观测（`get_obj_names`、`get_obj_pos`、`get_bbox`、`get_color`、`is_obj_visible`）与动作原语（`put_first_on_second`、`goto_pos`、`follow_traj`），同时创建 `LMPFGen`（`create_new_fs_from_code` + `FunctionParser` AST 遍历 + `create_f_from_sig`）以及低层语义解析 `LMP`（`parse_obj_name`、`parse_position`、`parse_question`、`transform_shape_pts`）与顶层 `lmp_tabletop_ui`；用户调用 `lmp_tabletop_ui(user_input, context)` 后完成「生成代码 → 递归定义缺失函数 → `exec_safe` 沙箱执行 → 调用 `PickPlaceEnv.step` 与 `Robotiq2F85`」。

## 原文局限（Sec. V & Appendix A/F/I）

1. **受限于上暴露 API 与感知表达力：** 无法感知或表述底层检测器/VLM 未覆盖的物理量（如轨迹是否「颠簸」或「更呈 C 形」），也未解决重复同名物体的持久化身份追踪（Appendix I）。
2. **依赖预设可行性与固定参数粒度：** 假设指令物理可行、底层原语本身可执行；无法先验判断生成代码是否正确，也不支持运行时依据物理执行结果闭环自动调试或调节 PD/阻抗增益（Appendix A 中作者指出当时 OpenAI edit API 改错不稳定，未采用）。
3. **跨本体与长复杂度瓶颈：** 显著超出 Examples 长度或抽象层级的指令（如「用积木搭房子」）以及跨异构接口的零样本适配依然脆弱，且依赖高水准编码底座模型（小模型在分层代码生成上甚至可能掉点）。

## 参考链接

- 论文全文（本地归档核对源）：<https://arxiv.org/abs/2209.07753>（v4 PDF）
- 项目官网：<https://code-as-policies.github.io>
- 官方代码目录：<https://github.com/google-research/google-research/tree/master/code_as_policies>

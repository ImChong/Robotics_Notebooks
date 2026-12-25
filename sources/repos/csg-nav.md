# CSG-Nav 公开源码

- **仓库：** <https://github.com/G-SEI-Lab/CSG-Nav>。
- **固定提交：** <https://github.com/G-SEI-Lab/CSG-Nav/tree/b2c8522a2ac483f5a7d1bde17ba5882b19bdebff>（2026-05-28；早于11月预印本）。
- **论文：** <https://arxiv.org/abs/2611.11978>
- **项目页：** <https://xr-ui.github.io/CSGNav.github.io/>，其 Code 链接 xr-ui/CRG-Nav 实际重定向当前仓库。
- **核对范围：** README及完整树，WMNav_agent.py、WMNav_env.py、custom_agent.py、custom_env.py、api.py、simWrapper.py、utils.py 核心方法、接口和变体索引；不运行大型模型、外部服务、仿真或真机，不执行已提交pyc。CPU 从固定源码 AST 提取原标签匹配和 bbox 选择函数，用合成输入检查同义词、置信门槛与最高置信框选择，均通过；不等于检测器推理。
- **通读：** 已完成

## 可见运行链与版本差异

- Env 初始化从 cfg 动态选择 agent 类；run_experiment/_run_episode 调用 WMNavEnv._step_env 和 SimWrapper.step。README Getting start 为空，无环境配置、外部模型权重、复现 CLI 或定版实机配置。
- WMNavEnv._step_env 收集12张图（11次约30°旋转），奇数位置用作6方向，navigability 建掩码，make_curiosity_value→update_curiosity_value→make_plan→转向→agent.step→仿真。WMNavAgent.make_curiosity_value 直接将全景发送 PredictVLM，不证实论文中双语义源 LLM 二次评分的完整链；api.py 有 Qwen/Gemini 外部模型客户端，不代表论文 4B 本地端部署。
- WMNavAgent.gen_gaussian_weight 构造1000×1000数组，σ=100格；update_curiosity_value 在掩码内以 c_prev/c_obs 加权更新 V 和 C，加1e-6 防分母零；cconf_map 形状变化或未存在初始化0.2。reset 显式重置 cvalue_map=10，未见同处清空 cconf_map。
- WMNavAgent._choose_action 在候选存在时用 YOLO 检测、pick_best_bbox(conf_th=0.25) 后估计世界坐标，ROI有效深度中值加中心像素反投影；历史位置 append。_stopping_module 使用历史均值 XZ 平面距离1m，不是论文最近三帧与当前语义硬门。
- custom_agent.py另有 a–f/CustomAgent、custom_env.py 多变体，部分阈值0.8；未见发行配置说明哪套对应论文结果。discrete_nav_controller.py为空。仓库未见 LICENSE，不能假定允许商业/再分发。代码含硬编码路径及外部服务配置；未直接使用。
- [CSG-Nav](../../wiki/entities/paper-csg-nav.md)

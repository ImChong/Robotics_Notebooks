# The Blind Skateboarder 官方项目页与发布

- **URL：** <https://aditya.bhatts.org/TheBlindSkateboarder/>
- **机构发布：** <https://www-live.dfki.de/en/web/news/the-blind-skateboarder>（2026-12-21）
- **论文：** [arXiv:2612.11084v1](../papers/blind_skateboarder_arxiv_2612_11084.md)
- **核对范围：** 项目页全部正文、八技能说明、长板与翻板实验、参考动作、训练、串接、浏览器交互说明、鸣谢；DFKI 发布全文；浏览器入口及已发布 bundle 中控制相关逻辑、Mount ZIP manifest 与文件清单。
- **通读：** 已完成
- **核查日期：** 2026-12-22

## 公开材料与边界

- 4.29 m 长板与 0.79 m 标准板对照为 Walk the Dog 仿真示例；前脚起点均距板头 17 cm，寻找尾部分别用 10.56 / 0.26 s；准备窗口分别 14 / 4 s。四种翻转初始方向的登板演示均在 3 s 内上板，但不是随机大样本统计。
- 官网区分 G1 非对称 PPO 与标准化仿真实验的 SuperMimic/BlinkMimic 学习动力学训练；论文 v1 描述 Isaac Lab PPO 及 MuJoCo 评测，不假定新版网站实验与旧论文表格完全同一配置。
- 真机场地视频与室外演示有据；Kickflip 双脚重新接触板后失衡，DFKI 明确当前不能稳定继续滑行，尚无转向技能。七技能连续线路为仿真。官网额外给出 AGIBOT X2 Ultra 参考动作，不能据此认定两本体共用权重。
- **开放状态：** 可运行的[浏览器仿真](https://aditya.bhatts.org/TheBlindSkateboarder/static/play/index.html)，可下载部署包（部分公开，非完整训练源码）。未找到官方训练/真机部署仓库、可再分发许可或训练数据集。 [第三方许可说明](https://aditya.bhatts.org/TheBlindSkateboarder/static/play/THIRD-PARTY-NOTICES.txt) 区分软件组件许可与权重、模型、艺术资产条款，不把组件许可证套给整套策略。

## 浏览器入口静态核验

- [explore.js](https://aditya.bhatts.org/TheBlindSkateboarder/static/js/explore.js) 点击 Play 后插入 iframe；其 [player.js](https://aditya.bhatts.org/TheBlindSkateboarder/static/play/player.js) 是压缩后的部署代码，SHA-256 `c4c0664cb98a7ee97cc6e6447885fafcda0cded141a627ffb46947c1110e2da8`。
- 入口加载 physics.bin、inference.bin、八技能和 Walk/Bail 的 ZIP，`Lg.create` 后 `addPolicyBundle`。读取 manifest，`step` 按 dt 与 decimation 调度 `policyStep`，每个物理子步经过命令延迟、`applyTorques`、`mj_step`。具体方法 `buildObservation` 拼历史，actor `session.run` 与 sidecar 并行，`updateCommandedTargetsFromActions` 映射关节目标；sidecar 的 failure_logit 用于界面自动 Bail，不等于将板位姿送给 actor。
- [mount.zip](https://aditya.bhatts.org/TheBlindSkateboarder/static/play/policies/mount.zip) 已实际下载并读取 manifest.json、ZIP 清单，含 policy.onnx、sidecar.onnx、参考动作 JSON、scene.xml、网格。SHA-256 `4d288fca2c88ffdf4a0799e4cb2bacc0c49cd9be12c35ffc987779a58df73aa5`。
- Mount manifest：historyLength=5，obsDim=850，actionDim=29，dt=0.004，decimation=5；termOrder 为 command 58、motion_descriptor 16、motion_anchor_ori_b 6、base_ang_vel 3、joint_pos 29、joint_vel 29、actions 29，每项乘 5。代码按 termOrder 依次拼接每项历史（先旧后新），不是逐帧拼成 170×5。此为网页 Mount 配置，不推广至所有技能或真机接口。
- 只静态检查官方部署资源；未执行网页仿真、ONNX 数值对照或硬件复现，未下载全部技能包。

## 关联

- [wiki 详情](../../wiki/entities/paper-blind-skateboarder.md)

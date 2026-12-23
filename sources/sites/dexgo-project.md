# DexGO 官方项目与浏览器推理

> 来源归档（site）

- **标题：** DexGO: Dexterous Grasp Transition with Object Relocation
- **类型：** site
- **链接：** <https://egoista0326.github.io/dexgo/>
- **交互演示：** <https://egoista0326.github.io/dexgo/demo/>
- **论文：** [arXiv:2611.36195v1](../papers/dexgo-arxiv-2611-36195.md)
- **机构：** 苏黎世联邦理工（ETH Zürich）
- **入库日期：** 2026-12-23
- **核对范围：** 官方项目页和 demo 页面全文、项目页公开的 JS 推理路径、两手网络权重清单与二进制、物体清单和控制配置；未逐帧观看视频，不宣称训练/真机源码审计。
- **通读：** 已完成

## 开放边界

页面 Code 标明 soon，未找到正式训练或者机器人部署仓库、完整数据集发布及 DexGO 权重/代码独立许可证。**但浏览器推理已经部分可获取**：可直接读取网页下的 JS 模块、两套 float32 actor 参数、场景配置。演示仅两种杆形物体，不代表论文完整评测集。网页资产无需登录可下载不等于获得开源许可证。

## 实际核对的浏览器入口

- [main.js](https://egoista0326.github.io/dexgo/demo/app/main.js) 创建 Web Worker、选择手和物体、展示帧。
- [sim.worker.js](https://egoista0326.github.io/dexgo/demo/app/sim.worker.js) 加载 MuJoCo、每只手的 MLP 和物体索引，创建 World、Episode、Generator、ChainRunner；随机、选定任务和手动目标。
- [loop.js](https://egoista0326.github.io/dexgo/demo/engine/loop.js)：Episode.step 读取当前状态、编码、推理、动作解码、PD 与物理迭代、检查目标；[encoder.js](https://egoista0326.github.io/dexgo/demo/engine/encoder.js)、[mlp.js](https://egoista0326.github.io/dexgo/demo/engine/mlp.js)、[control.js](https://egoista0326.github.io/dexgo/demo/engine/control.js)、[world.js](https://egoista0326.github.io/dexgo/demo/engine/world.js)、[chain.js](https://egoista0326.github.io/dexgo/demo/engine/chain.js) 为核心路径。
- MANO [actor 清单](https://egoista0326.github.io/dexgo/demo/assets/policy/actor_mlp.json) / [控制配置](https://egoista0326.github.io/dexgo/demo/assets/objects/control.json) / [物体索引](https://egoista0326.github.io/dexgo/demo/assets/objects/index.json)；Sharpa [actor 清单](https://egoista0326.github.io/dexgo/demo/assets/sharpa_local/policy/actor_mlp.json) / [控制配置](https://egoista0326.github.io/dexgo/demo/assets/sharpa_local/objects/control.json) / [物体索引](https://egoista0326.github.io/dexgo/demo/assets/sharpa_local/objects/index.json)。
- 2026-12-23 下载清单及对应 actor_mlp.bin，文件分别 962256 / 975624 字节，与清单一致。SHA256 MANO `1d9f486d8e2f297e6b216c24a4f62b12b0d115c54212997255924596bb78d0ae`；Sharpa `b9e5c33ba7c3f802e72793cd4f40faa8acb2d4cd74a8509f13c2cab93ca5669e`。用 Node 执行作者 MlpPolicy.create / act 对合成全零向量进行一次 CPU 前向，输出 26/28 维且均有限。只是推理维度烟测，不是任务成功或浏览器闭环复现。
- 演示 control.json 的 policy_dt=0.05、physics_dt=1/480、decimation=24；原论文 S3 是训练仿真120Hz、策略20Hz。演示 Gate 15mm/15°、速度0.05m/s和1rad/s、3步，未检查论文要求的指误差和至少两指接触；ChainRunner 还设置10步 dwell，失败会重新初始化。演示 UI 的 SPEED=2 不代表推理测得40Hz。勿与论文严格成功率混用。

## 对 wiki 的映射

- [DexGO](../../wiki/entities/paper-dexgo.md)

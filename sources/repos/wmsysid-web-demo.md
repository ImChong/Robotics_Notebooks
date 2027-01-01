# WMsysID 浏览器演示仓库

- **类型：** repo
- **链接：** https://github.com/wenxichen2746/WMsysID
- **核对版本：** [ae11ddaf](https://github.com/wenxichen2746/WMsysID/tree/ae11ddaf420b57e0e0e4a4ad529937600e3a585a)，2026-12-22 核查
- **项目页：** [WMsysID](../sites/wmsysid.md)
- **论文：** [arXiv:2612.25700v1](../papers/wmsysid-arxiv-2612-25700.md)

| 资源 | 可获取范围 |
| --- | --- |
| 代码 | 静态站、G1 控制循环、六参数辨识和资产生成工具。README 的训练入口 `tools/train_wm.py` 依赖另行提供的 `wmsysid` 包。仓库未声明整体许可证，第三方组件见 `NOTICE.md`。 |
| 数据 | `assets/test/` 的自测参考数据和 `tools/export/trace.npz` 的仿真对照轨迹可下载。演示训练集由 `tools/collect.py` 生成，未发现训练集归档或论文 MK1 真机日志。 |
| 权重 | `assets/policy/weights.bin` 和 `assets/wm/weights.bin` 分别提供 G1 行走策略和演示世界模型，另有 `tools/export/policy.onnx`。未发现论文完整实验权重或 MK1 部署模型。 |

按 README 在静态站目录通过 HTTP 服务打开 `index.html`，`test.html` 是自测入口。已核对 `js/main.js`、`js/sim.js`、`js/policy.js`、`js/worker.js` 和 `js/wm.js` 的调用关系。

## 2027-01-02 增量复核

HEAD 仍为 ae11ddaf420b57e0e0e4a4ad529937600e3a585a，项目仍称论文实现 coming soon。官方 [test.html](https://wenxichen2746.github.io/WMsysID/test.html) 在云浏览器实际运行，7/7通过。两组 loss 61.8308/79.9424 与预生成 autograd 参考一致到四位小数；梯度相对误差9.2e-8、2.9e-7，末帧最大绝对差1.1e-6、1.5e-6；质量38.0411kg、初始观测/首次动作通过；0.5s/2s状态差1.9e-7/2.9e-7；4s后高度0.740m/速度0.56m/s，控制步2.19ms。仅运行发布的浏览器自测和预生成参考，不重新运行 Python 训练/真机。

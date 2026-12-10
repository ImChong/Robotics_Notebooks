# shikharbahl/vrb

- **URL：** <https://github.com/shikharbahl/vrb>
- **项目页：** <https://robo-affordances.github.io/>
- **通读：** 已完成
- **核对范围：** 通读 `shikharbahl/vrb@a3aaa272` 的 `README.md`、`demo.py`、`inference.py`（`LangSAM` 物体检测、`VRBModel.inference` 与 `TrajAffCVAE` 预测接触点与后接触轨迹、`GaussianMixture` 采样与热力图叠加）。

## 运行入口核对

- **提交及入口：** [`shikharbahl/vrb@a3aaa272`](https://github.com/shikharbahl/vrb/tree/a3aaa272fddfa6c766d1a0069b486c6cece60f31) · [`demo.py`](https://github.com/shikharbahl/vrb/blob/a3aaa272fddfa6c766d1a0069b486c6cece60f31/demo.py)、[`inference.py`](https://github.com/shikharbahl/vrb/blob/a3aaa272fddfa6c766d1a0069b486c6cece60f31/inference.py)
- **核对结果：** `demo.py` 构建 `TrajAffCVAE` 与 `VRBModel` 并加载权重后调用 `run_inference`：先用 `LangSAM` 检测可交互物体框并裁剪，送入 `net.inference(inp_img)` 预测接触热图与轨迹，再经 GMM 采样接触点叠加渲染输出。
- **对应条目：** [VRB](../../wiki/entities/paper-aff-2304-08488-affordances-from-human-videos-as-a-versatile-representat.md)

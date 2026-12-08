# MANO 官方站点与许可归档（mano.is.tue.mpg.de）

> 来源归档（官网核查 · 步骤 2.5）

- **官方主页：** <https://mano.is.tue.mpg.de/>
- **下载入口：** <https://mano.is.tue.mpg.de/download.php>（需注册并同意非商业科研许可后登录下载模型、配准网格与示例代码）
- **许可页面：** <https://mano.is.tue.mpg.de/license.html>
- **核查日期：** 2026-12-08
- **核对范围：** 核查主页正文、版本更新日志（News）、BibTeX 与许可协议全文（`license.html`）。
- **通读：** 已完成

---

## 官方发布版本与生态演进（主页 News）

- **Model/Code Versions：**
  - `v1.0`（2017-11-22）：初始模型发布（shape space 未做单位方差缩放）。
  - `v1.1`（2018-05-14）：按单位方差缩放 shape space（`shapedirs`）后更新 MANO PKL 模型文件。
  - `v1.2`（2019-01-16）：模型文件未变，修复代码缺陷并补充 3D viewer 可视化示例。
- **后续发布记录（主页 News 实录）：**
  - 2019-11：补充 Tzionas et al. (IJCV 2016) HCI 数据集的 MANO 拟合。
  - 2021-11：支持通过 `vchoutas/smplx/tree/master/transfer_model` 在 SMPL / SMPL+H / SMPL-X 之间转换。
  - 2026-05-05：发布适配 Blender 4.5+ 的 SMPL+H 资源。
  - 2026-05-11：发布带 300 维形状成分（female / male / neutral）的 SMPL+H。
  - 2026-06-30：在 GitHub `smpl-unreal` 仓库支持 Unreal Engine SMPL+H / SMPL-X 集成。

---

## 开源与许可边界（`license.html` 原文核对）

- **权利方：** Max Planck Institute for Intelligent Systems（MPI）与 Max Planck Institute for Biological Cybernetics（KYB），由 Max-Planck-Gesellschaft（MPG）持有版权与专利权。
- **授权范围：** 授予单一被许可人个人、非排他、不可转让、免费的许可，允许在受控计算机上安装并修改/衍生，**仅限非商业科学研究、非商业教育或非商业艺术项目**。
- **明确禁止：** 禁止商业用途、军事、监控、色情或诽谤用途；禁止以该数据/软件训练用于上述禁止用途的神经网络/算法；**禁止未经 Max-Planck 书面许可向第三方再分发、共享、转售或转授权**（各下游开源仓库如 `HO-3D`、`WuJi-Ego-Mint`、`WiLoR` 均要求用户自行到 `mano.is.tue.mpg.de` 注册下载 MANO 资产，不得打包随仓分发）。

---

## 对 wiki 的映射

- 概念主节点：[`wiki/concepts/mano.md`](../../wiki/concepts/mano.md)
- 论文全文归档：[`sources/papers/mano_embodied_hands_arxiv_2201_02610.md`](../papers/mano_embodied_hands_arxiv_2201_02610.md)

# RussTedrake/underactuated：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/RussTedrake/underactuated
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `e0b1d087b81634216252814bfe8078a98c1231b8` 下通读 `README.md`、`LICENSE.TXT`、`pyproject.toml`、`underactuated/package.xml`、`underactuated/__init__.py`、`.github/workflows/main.yml`、`AGENTS.md`、`book/acrobot/test_notebooks_acrobot.py`、`book/contact/test_notebooks_contact.py`、`book/dp/test_notebooks_dp.py`、`book/figures/README.md`、`book/figures/autapse_dash.py` 与 `book/figures/autapse_streamlit.py`。
- **通读：** 已完成
- **核对的提交：** `e0b1d087b81634216252814bfe8078a98c1231b8`
- **README：** https://github.com/RussTedrake/underactuated/blob/e0b1d087b81634216252814bfe8078a98c1231b8/README.md
- **维护方短描述：** The course text for MIT 6.832 (and 6.832x on edX)
- **核对结论：** 该仓库既是 MIT 6.832《Underactuated Robotics》课程讲义源码，也包含基于 Poetry 与 `drake>=1.58.0` 构建的 `underactuated` Python 辅助库及可运行 Jupyter Notebook 与交互式图形脚本。CI（`.github/workflows/main.yml`）通过 `poetry install --all-extras --with dev` 与 `pytest` 对 `book/`、`solutions/` 下各章节 Notebook 执行自动化回归测试。`LICENSE.TXT` 声明全仓采用 BSD 3-Clause 开源许可（`underactuated/package.xml` 标注为 `BSD`），Python 环境要求 `>=3.12,<4.0`。

## 已核对的关键上游文件

- [pyproject.toml](https://github.com/RussTedrake/underactuated/blob/e0b1d087b81634216252814bfe8078a98c1231b8/pyproject.toml)
- [underactuated/__init__.py](https://github.com/RussTedrake/underactuated/blob/e0b1d087b81634216252814bfe8078a98c1231b8/underactuated/__init__.py)
- [.github/workflows/main.yml](https://github.com/RussTedrake/underactuated/blob/e0b1d087b81634216252814bfe8078a98c1231b8/.github/workflows/main.yml)
- [book/figures/autapse_dash.py](https://github.com/RussTedrake/underactuated/blob/e0b1d087b81634216252814bfe8078a98c1231b8/book/figures/autapse_dash.py)

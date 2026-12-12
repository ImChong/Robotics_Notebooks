# fourier-grx-client

> 来源归档（国内具身开源全景）

- **标题：** fourier-grx-client
- **类型：** repo
- **机构：** 傅利叶智能
- **链接：** https://github.com/FFTAI/fourier-grx-client
- **分类：** SDK/驱动
- **入库日期：** 2026-09-06
- **一句话说明：** 傅利叶智能 开源项目 fourier-grx-client（SDK/驱动），见 [国内具身开源全景](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)。
- **沉淀到 wiki：** [`wiki/entities/cn-os-fourier-grx-client.md`](../../wiki/entities/cn-os-fourier-grx-client.md)

## 开源状态

- **已开源**：公开仓库（以 README 与 release 为准）。

## 对 wiki 的映射

- [wiki/entities/cn-os-fourier-grx-client.md](../../wiki/entities/cn-os-fourier-grx-client.md)

## 一手资料核对

- **通读：** 已完成
- 核对日期：2026-12-12。
- 固定快照：[`94b14a1`](https://github.com/FFTAI/fourier-grx-client/tree/94b14a1)。归档通读范围为仓库 README 与以下公开示例/接口文件，不是对整个仓库或外部依赖的审计。
- [`LICENSE`](https://github.com/FFTAI/fourier-grx-client/blob/94b14a1/LICENSE)
- [`README.md`](https://github.com/FFTAI/fourier-grx-client/blob/94b14a1/README.md)
- [`pyproject.toml`](https://github.com/FFTAI/fourier-grx-client/blob/94b14a1/pyproject.toml)
- [`src/fourier_grx_client/client.py`](https://github.com/FFTAI/fourier-grx-client/blob/94b14a1/src/fourier_grx_client/client.py)

- 结论：客户端结合同步调用与订阅，提供与 GRx 运行服务的接口；需要将目标、反馈与机器人的当前控制模式分开。
- 验证边界：源码静态核对不证明实机控制频率、闭环时延或异常断连行为。 本次未启动仿真或连接硬件。

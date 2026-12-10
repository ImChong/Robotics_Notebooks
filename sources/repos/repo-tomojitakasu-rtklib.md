# tomojitakasu/RTKLIB：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/tomojitakasu/RTKLIB
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`readme.txt`、`app/rtkrcv/rtkrcv.c`、`app/rnx2rtkp/rnx2rtkp.c`、`app/rtklaunch/launchmain.cpp` 与 `app/appcmn/` 公共窗口模块（提交 `71db0ffa0d`）。
- **通读：** 已完成
- **核对的提交：** `71db0ffa0d9735697c6adfd06fdf766d0e5ce807`
- **README：** https://github.com/tomojitakasu/RTKLIB/blob/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/readme.txt
- **核对结论：** RTKLIB 是由高须知二（Tomoji Takasu）开发的经典开源 GNSS 标准定位与精密定位程序包，支持 GPS、GLONASS、Galileo、QZSS、BeiDou 与 SBAS，涵盖单点、DGPS、RTK 动态/静态/移动基线以及精密单点定位（PPP）等模式，并兼容 RINEX 2.x/3.x、RTCM 2.3/3.x、BINEX、NTRIP、SP3 与多种接收机私有原始电文。核心库及控制台应用（CUI APs）完全采用 ANSI C（C89）编写，可在 Linux/UNIX 上通过 gcc 与 POSIX pthread（可选 LAPACK/BLAS 或 Intel MKL）编译，典型入口包括实时定位服务台 `app/rtkrcv/rtkrcv.c`（基于 `rtksvr_t`、NTRIP/串口/TCP 流与命令解释器）与事后解算工具 `app/rnx2rtkp/rnx2rtkp.c`（调用 `postpos` 处理 RINEX 观测/星历文件）；Windows 桌面 GUI 工具（`RTKNAVI`、`RTKPOST`、`RTKPLOT`、`RTKLAUNCH` 等）则基于 C++ 与 Embarcadero/Borland VCL 构建。仓库未设置独立 `LICENSE` 文件，但 `readme.txt` 明确说明自 ver.2.4.2 起软件整体采用 **BSD 2-Clause 协议**（附两条针对 Windows 随附二进制组件的说明，早期 <=2.4.1 版本曾为 GPLv3）。本次核对仅基于静态源码与说明文档，未执行 gcc 编译或观测文件解算测试。
- [readme.txt](https://github.com/tomojitakasu/RTKLIB/blob/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/readme.txt)
- [app/rtkrcv/rtkrcv.c](https://github.com/tomojitakasu/RTKLIB/blob/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/app/rtkrcv/rtkrcv.c)
- [app/rnx2rtkp/rnx2rtkp.c](https://github.com/tomojitakasu/RTKLIB/blob/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/app/rnx2rtkp/rnx2rtkp.c)
- [app/rtklaunch/launchmain.cpp](https://github.com/tomojitakasu/RTKLIB/blob/71db0ffa0d9735697c6adfd06fdf766d0e5ce807/app/rtklaunch/launchmain.cpp)

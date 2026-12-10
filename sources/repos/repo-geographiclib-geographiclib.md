# geographiclib/geographiclib：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/geographiclib/geographiclib
- **入库日期：** 2026-12-10
- **核对范围：** README.md 全文、MIT LICENSE、LocalCartesian 官方接口与实现、测地线和局部坐标示例。
- **通读：** 已完成
- **核对的提交：** `48959dfc4a581ad29f76b526726a801473767c98`
- **README：** https://github.com/geographiclib/geographiclib/blob/48959dfc4a581ad29f76b526726a801473767c98/README.md
- **维护方短描述：** Main repository for GeographicLib
- **核对结论：** GeographicLib 的测地线正解从起点、方位和距离求终点；反解从两端坐标求距离。机器人定位常用的 LocalCartesian 是另一套接口：以给定经纬度和椭球高建立原点，将观测转到地心直角坐标，减去原点再旋转到本地东、北、天坐标。经纬度输入为度，椭球高和位置输出为米；不是海拔，也不等于 NED。核对的是 C++ 库接口与官方示例，不代表验证了任一定位算法精度。
- [include/GeographicLib/LocalCartesian.hpp](https://github.com/geographiclib/geographiclib/blob/48959dfc4a581ad29f76b526726a801473767c98/include/GeographicLib/LocalCartesian.hpp)
- [src/LocalCartesian.cpp](https://github.com/geographiclib/geographiclib/blob/48959dfc4a581ad29f76b526726a801473767c98/src/LocalCartesian.cpp)
- [examples/example-Geodesic.cpp](https://github.com/geographiclib/geographiclib/blob/48959dfc4a581ad29f76b526726a801473767c98/examples/example-Geodesic.cpp)
- [examples/example-LocalCartesian.cpp](https://github.com/geographiclib/geographiclib/blob/48959dfc4a581ad29f76b526726a801473767c98/examples/example-LocalCartesian.cpp)
- [LICENSE.txt](https://github.com/geographiclib/geographiclib/blob/48959dfc4a581ad29f76b526726a801473767c98/LICENSE.txt)

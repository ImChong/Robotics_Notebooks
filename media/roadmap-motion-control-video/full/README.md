# 全栈成长主路线 · 白天与黑夜

[白天版 MP4](preview/fullstack-light.mp4) · [黑夜版 MP4](preview/fullstack-dark.mp4) · [字幕](preview/fullstack.zh.vtt) · [章节表](preview/chapters.json) · [按时间查原文和代码](preview/SOURCES.md)

双足机器人往前走了五秒，最后只差 0.10 毫米，为什么没通过验收？从这次步行仿真的延迟故障出发，先分清目标、状态和动作，再看运动学、控制、学习、感知与部署分别能解决什么。最后用一次红色物体取放任务，比较顺利完成、抓空后恢复和重试失败的三份记录。

![同一时刻的两种画面，左侧白天、右侧黑夜。依次为机械臂转轴、足底接触和模型调用频率。](preview/frames.jpg)

## 怎么看

- 两版各 1 小时 16 分 04 秒，含 24 个 MP4 章节，最后两分钟按章列出资料。画面已带简体中文字幕。另附的 1,236 条 WebVTT 字幕可用于查找原句。
- 仓库提供 1600 × 900 完整评审片。制作脚本同时输出 1920 × 1080 母版。四份文件使用同一条中文旁白。宣传片的 Alnilam 男声、语气设置和读音规则沿用到本片。
- 本目录跟随[路线网页](https://imchong.github.io/Robotics_Notebooks/roadmap.html?id=roadmap-motion-control)的两套配色，保留网站原版入口。图示颜色由 [board.py](board.py) 读取[网页样式表](../../../docs/style.css)，坐标、曲线和强调项逐个绘制。
- 在本目录运行 `python3 player.py`，双击生成的 `preview/index.html` 即可离线观看。点击右侧或下方章节跳转，展开视频下方的资料区可看当前章的一手来源。切换白天与黑夜时保留播放位置、倍速和暂停状态。把页面和两份同名 MP4 放在一起即可复制到其他设备。

| 时间 | 建议先看 | 可以试着回答 |
| --- | --- | --- |
| 00:00:00 | 开场与三条学习入口 | 为什么要看全过程？ |
| 00:05:37 | L−1 至 L3 | 同样转九十度，夹爪基座的位置为什么可能不变？ |
| 00:21:08 | L4 至 L4.4 | 只看脚下的位置，能判断机器人能否停住吗？ |
| 00:38:28 | L5 至 L7 | 怎样从一次失败中区分策略、标定与时序问题？ |
| 00:56:26 | L8 至 L12 | 一次预测多少个动作，实际会执行多少个？ |
| 01:10:58 | 综合回放 | 一帧图像能证明物体已经放稳了吗？ |
| 01:14:03 | 片尾资料 | 各章的论文、官方文档与实验代码在哪里？ |

机械臂镜头使用 [AgileX PiPER](https://github.com/agilexrobotics/Piper_ros/tree/f2ec6a67e1f404bcb478529e89861ccdf43fa298/src/piper_description) 的关节链与网格。足底接触镜头使用 [Unitree G1](../l41/g1/README.md) 的模型与碰撞几何。两者都由 Blender 根据 URDF 绘制。镜头中的姿势用于讲解几何关系。步行与取放数值来自[教学程序](../../../examples/roadmap/README.md)，论文数据和教学算例在对应章节分别标明。请勿把示意动作直接发给实机。

## 验收

以下命令均在本目录执行。验收已提交的片子只需 Python 3.10 及以上、FFmpeg 和 ffprobe，无需联网或调用合成服务。

```sh
python3 verify_full.py --decode
```

逐句比对时间码与讲稿，核对章节名、关键帧、画面时间戳和音轨摘要，完整解码两版并测量综合响度与真峰值。时间表中的 `fps: 25` 表示每秒 25 个时间单位，例如 `start / 25` 为该章起始秒数。视频采用可变帧率，静止画面持续到下一次更新。

## 重制

1. [章节脚本](chapters/)包含屏幕内容、讲稿与引用。每行以竖线分隔显示稿和读音稿，无分隔符时两者相同。第 9 章复用 [L4.1](../l41/README.md) 的讲稿、评审音轨和接触几何，将资料集中到全片片尾。
2. 制作环境用 Linux、FFmpeg（含 libx264）、curl、Blender 5.3.1、Fontconfig、Cairo、Noto Sans CJK SC 和 DejaVu Sans。Geist 与 Geist Mono 读取仓库内的字体。先按 [G1 说明](../l41/g1/README.md)渲染两个机位，再回到本目录运行以下命令。模型和中间文件保存在本地缓存目录。
3. `narrate.py` 会调用 Google Cloud **计费服务**，使用应用默认凭据和环境变量 `GOOGLE_CLOUD_PROJECT`。同一幕只合成一次供两个主题复用。已有录音缓存时可跳过此步。其他命令均不会调用付费语音服务。重新合成时语速和时长可能变化，需要重建时间线并复核发音。

```sh
python3 -m pip install numpy pycairo Pillow fonttools brotli av google-genai faster-whisper edge-tts
python3 -c 'from faster_whisper.utils import download_model; download_model("small")'
python3 fetch.py
blender --background --factory-startup --python-exit-code 1 --python piper.py
python3 narrate.py
python3 align.py
python3 cut.py
python3 film.py
for mode in light dark; do
  python3 encode.py "$mode"
  python3 encode.py "$mode" --join
  python3 review.py "$mode"
done
python3 verify_full.py --master --decode
python3 verify_full.py --decode
python3 player.py out
python3 player.py
```

`film.py` 输出逐幕检查图，可指定章节，例如 `python3 film.py 5 9 21`。只改这几章画面时，分别执行 `python3 encode.py light 5 9 21` 和对应的 dark 命令，再为每个主题执行合片、评审版转码与验收。改变文字断句或幕的顺序后，先清除对应幕的对齐缓存，再执行对齐和剪辑。

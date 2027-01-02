# L4.1 · 只靠左脚，能停住吗？

[观看样片（MP4）](preview/l41.mp4) · [逐句字幕（WebVTT）](preview/l41.zh.vtt) · [讲稿与读音](story.py) · [一手资料、公式与复算表](SOURCES.md) · [24 章升级计划 #5024](https://github.com/ImChong/Robotics_Notebooks/issues/5024)

两次回放，蓝点都在脚下。假设从这一刻起不再换脚，也没有新扰动，哪一组能靠调整脚底受力逐渐停住？

[![开场、足底接触、1.30 秒对照与全程误差](preview/frames.jpg)](preview/l41.mp4)

本片供独立评审，保留[运动控制主路线](https://imchong.github.io/Robotics_Notebooks/roadmap.html?id=roadmap-motion-control)及原长片的全部入口。MP4 约 4 分 56 秒，1920 × 1080，25 fps，含 19 个章节。画面已经带有简体中文字幕，另附的 VTT 供检索、对照和后续制作，播放时无需再叠加。

## 建议复看片段

| 片中位置 | 可以核对什么 |
| --- | --- |
| 00:00 | 先猜答案。只看蓝点能否判断？ |
| 00:27 | Blender 的 G1 从单脚四点接触变为双脚八点接触。青色区域表示几何凸包。 |
| 01:22 | 侧视模型的假设、力三角形和加速度方向。 |
| 02:08 | 用速度补上一段距离。固定支撑时，捕获点为何可以区分两种结果？ |
| 02:39 | 区分经典预览控制与本例的给定轨迹。控制时刻和采样时刻何时分开？ |
| 03:09 | 对齐仿真时刻 1.30 s，再看 1.40 s 预定落脚时支撑区间的变化。 |
| 03:41 | 先判断 1.60 s 能否原地停住。留三秒思考，下一幕对照 1.62 s 的首次限幅。 |
| 04:06 | 终点误差和全程误差给出不同结论。04:43 起列出一手资料。 |

G1 只用于展示接触几何。位置、速度和误差来自仓库的[平面教学程序](../../../examples/roadmap/walk.py)，采用同一初态、计划脚步、噪声序列与扰动。捕获点通过仿真真值事后复算。这里没有测量 G1 的足底压力，也没有把这段动作发送给实机。

## 离线验收与重绘

以下命令均在本目录运行。Python 3.10 及以上、FFmpeg 与 ffprobe 即可复算和验收，无需模型文件、云端凭据或 GPU。

```sh
python3 replay.py
python3 verify.py
```

只改画面时，先按 [G1 说明](g1/README.md)用 Blender 生成两个机位，再安装 Pycairo、Pillow 和字体 Noto Sans CJK SC、DejaVu Sans。FFmpeg 需要支持 libx264。下面两条命令从 MP4 的章节与 VTT 还原时间线。第二条会重新生成评审版 MP4，直接复制原 AAC 音轨。

```sh
python3 render.py --reuse --proof
python3 render.py --reuse
python3 verify.py
```

## 改讲稿与重新配音

1. [story.py](story.py) 中每行是一条字幕，竖线右侧可另写读法。场景的关键动作跟随分句的开始时间，增删分句时一起检查 [render.py](render.py) 的分句索引。末页使用 `outro.refs`。
2. 采用[宣传视频的配音设置](../../promo-short-video/build_audio.py#L31-L37)，模型为 `gemini-3.8-flash-tts`，男声为 `Alnilam`，共用其风格提示。本片使用 [Google Cloud 的 Gemini TTS](https://docs.cloud.google.com/gemini/platform/models/text-to-speech) 和应用默认凭据，项目由 `GOOGLE_CLOUD_PROJECT` 指定。**运行 voice.py 会对缺失的旁白发起计费请求。** 可给出单个场景名，例如 `python3 voice.py question`。引擎、音色、风格与读稿相同的 WAV 会复用。
3. 本次生成使用 google-genai 2.33.0、NumPy 2.2.6、faster-whisper 1.2.1。导入宣传片工具还需 edge-tts，本片只使用 Google 合成。时间对齐使用已缓存的 [faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small)，离线运行。初次准备模型时可以在联网环境运行 `python3 -c 'from faster_whisper.utils import download_model; download_model("small")'`。
4. [timeline.py](timeline.py) 按幕对齐实录，控制响度，生成音轨、章节和 VTT。当前录音采用 1.043 倍保调变速。重新合成可能改变时长及断句，需重新抽听，检查 `cache/proof/` 中每句的画面，并据实更新上方时间表和预览图。

```sh
python3 voice.py
python3 timeline.py --tempo 1.043
python3 render.py --proof
python3 render.py
python3 verify.py
```

原始音频、识别缓存、三维网格及中间帧留在本地。评审文件位于 `preview/`。

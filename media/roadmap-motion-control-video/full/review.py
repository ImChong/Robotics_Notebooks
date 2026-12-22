"""生成适合仓库预览的整片。默认保留本地 1080p 母版。"""

import argparse
import subprocess

from catalog import CACHE, FPS, PREVIEW


def picture(theme, n):
    src = CACHE / theme / f"{n:02}.mp4"
    dst = CACHE / "review" / theme / src.name
    dst.parent.mkdir(exist_ok=True, parents=True)
    if dst.is_file() and dst.stat().st_mtime > src.stat().st_mtime:
        return
    tmp = dst.with_suffix(".part.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "25",
            "-threads",
            "4",
            "-vf",
            "scale=1600:900:flags=lanczos",
            "-force_key_frames",
            "expr:gte(t,n_forced*20)",
            "-fps_mode",
            "vfr",
            "-enc_time_base",
            f"1:{FPS}",
            "-g",
            "625",
            "-bf",
            "0",
            "-an",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(dst)
    print(theme, n, dst.stat().st_size, flush=True)


def finish(theme):
    for n in range(1, 25):
        picture(theme, n)
    index = CACHE / f"review-{theme}.txt"
    index.write_text("".join(f"file 'review/{theme}/{n:02}.mp4'\n" for n in range(1, 25)))
    dst = PREVIEW / f"fullstack-{theme}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(index),
            "-i",
            str(CACHE / "voice.m4a"),
            "-f",
            "ffmetadata",
            "-i",
            str(CACHE / "markers.txt"),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map_metadata",
            "2",
            "-map_chapters",
            "2",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
    )
    print(dst, dst.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("theme", choices=["light", "dark"])
    p.add_argument("chapters", nargs="*", type=int)
    args = p.parse_args()
    if args.chapters:
        for n in args.chapters:
            picture(args.theme, n)
    else:
        finish(args.theme)

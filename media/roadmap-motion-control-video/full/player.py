"""用章节表和讲稿索引构建无需本地服务器的播放器。"""

import argparse
import json
from html import escape
from pathlib import Path

from catalog import PREVIEW, ROOT, read


def build(folder):
    table = json.loads((PREVIEW / "chapters.json").read_text())
    chapters, references = [], []
    for item in table["chapters"]:
        doc = read(item["n"])
        start = item["start"] / table["fps"]
        h, rem = divmod(int(start), 3600)
        m, s = divmod(rem, 60)
        chapters.append(
            f'<button data-time="{start}"><span>{escape(doc["level"])}</span>'
            f"<time>{h:02}:{m:02}:{s:02}</time><b>{escape(doc['title'])}</b></button>"
        )
        links = "".join(
            f'<li><a target="_blank" rel="noopener noreferrer" href="{escape(url)}">{escape(label)}</a> · {escape(topic)}</li>'
            for label, url, topic in doc["refs"]
        )
        references.append(f"<ul hidden>{links}</ul>")
    template = (ROOT / "player.html").read_text()
    page = template.replace("<!--CHAPTERS-->", "\n".join(chapters)).replace(
        "<!--SOURCES-->", "\n".join(references)
    )
    (folder / "index.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=PREVIEW)
    build(parser.parse_args().folder)

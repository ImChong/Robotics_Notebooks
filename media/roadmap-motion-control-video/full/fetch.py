"""下载与图库一致的 PiPER URDF 和视觉网格。"""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree

from catalog import CACHE

UPSTREAM = "https://raw.githubusercontent.com/agilexrobotics/Piper_ros/f2ec6a67e1f404bcb478529e89861ccdf43fa298/src/piper_description/"
ASSET = CACHE / "piper"


def fetch(name):
    dest = ASSET / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        part = dest.with_suffix(".tmp")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "-o", str(part), UPSTREAM + name], check=True
        )
        part.replace(dest)
    return dest


if __name__ == "__main__":
    robot = ElementTree.parse(fetch("urdf/piper_description.urdf"))
    targets = [
        m.get("filename").removeprefix("package://piper_description/")
        for m in robot.findall("link/visual/geometry/mesh")
    ]
    assert len(targets) == 10
    with ThreadPoolExecutor(4) as pool:
        for dest in pool.map(fetch, targets):
            print(dest.name, dest.stat().st_size)

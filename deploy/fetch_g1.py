"""Download only the pinned Menagerie 29-DoF G1 model, meshes and license."""

import argparse
import concurrent.futures
import hashlib
from pathlib import Path
import time
import urllib.request
from xml.etree import ElementTree as ET

REV = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REV}/unitree_g1/"
XML_SHA256 = "106adfe8ad759da081d4eaef3a34fc28d6c4c99f3c7f4a385decbac402a51489"
DEFAULT_DIR = Path.home() / ".cache" / "stepjepa" / REV


def fetch(root):
    def get(name):
        path = root / name
        if path.is_file():
            content = path.read_bytes()
        else:
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(URL + name, timeout=30) as stream:
                        content = stream.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
        if name == "g1.xml" and hashlib.sha256(content).hexdigest() != XML_SHA256:
            raise ValueError("Unexpected G1 model hash")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        return content

    tree = ET.fromstring(get("g1.xml"))
    names = ["LICENSE"] + ["assets/" + m.attrib["file"] for m in tree.findall("asset/mesh")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(get, names))
    print(root / "g1.xml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR)
    fetch(parser.parse_args().output)

import glob
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_file = None
_fonts = {}


def _font_file():
    global _file
    if _file is not None:
        return _file or None
    cands = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for pat in ("/usr/share/fonts/**/NotoSansCJK*.ttc", "/usr/share/fonts/**/NotoSansSC*.otf"):
        cands.extend(glob.glob(pat, recursive=True))
    for p in cands:
        if p and os.path.isfile(p):
            _file = p
            return p
    _file = ""
    return None


def put_cn(img, text, org, color, scale=0.7):
    size = max(16, int(round(32 * scale)))
    x, y = int(org[0]), max(0, int(org[1]) - size)
    rgb = (int(color[2]), int(color[1]), int(color[0]))
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    path = _font_file()
    key = (path, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
    ImageDraw.Draw(pil).text((x, y), text, font=_fonts[key], fill=rgb)
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img

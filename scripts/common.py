"""urban-render-studio 公用工具：时间码、感知哈希、中文标注、预览拼图。"""
import os

import cv2
import numpy as np

FONT_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def imread(path):
    """支持中文路径的读图。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, img, params=None):
    """支持中文路径的写图。"""
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img, params or [])
    if not ok:
        return False
    buf.tofile(path)
    return True


def timecode(seconds):
    """秒 → '01:54' 或 '01:02:03'。"""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_timecode(text):
    """'01:54' / '00:01:54' → 秒。"""
    parts = [float(p) for p in str(text).replace("：", ":").split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def dhash(img, size=8):
    """差分感知哈希，用于相邻帧去重。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return int("".join("1" if v else "0" for v in diff.flatten()), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


def _get_font(size):
    from PIL import ImageFont  # noqa: WPS433

    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return None


def label(img, text, size=None, margin=None, color=(255, 255, 255, 255), bg=(0, 0, 0, 150)):
    """在图片左上角写中文标签；无 PIL/中文字体时退化为色块 + ASCII。"""
    h, w = img.shape[:2]
    size = size or max(18, h // 30)
    margin = margin or max(10, h // 60)
    try:
        from PIL import Image, ImageDraw  # noqa: WPS433

        font = _get_font(size)
        if font is None:
            raise ImportError
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil, "RGBA")
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x, y = margin, margin
        draw.rounded_rectangle([x - 8, y - 4, x + tw + 8, y + th + 10], radius=6, fill=bg)
        draw.text((x, y), text, font=font, fill=color)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except ImportError:
        out = img.copy()
        ascii_text = text.encode("ascii", "ignore").decode() or "*"
        cv2.rectangle(out, (margin, margin), (margin + 12 * len(ascii_text) // 2 + 20, margin + size + 12), (0, 0, 0), -1)
        cv2.putText(out, ascii_text, (margin + 8, margin + size), cv2.FONT_HERSHEY_SIMPLEX, size / 40, (255, 255, 255), 1, cv2.LINE_AA)
        return out


def contact_sheet(images, labels, cols=4, cell_w=480, pad=8):
    """把多张图拼成带标签的预览图。"""
    rows = (len(images) + cols - 1) // cols
    cells = []
    for img, lab in zip(images, labels):
        h, w = img.shape[:2]
        cell = cv2.resize(img, (cell_w, int(h * cell_w / w)), interpolation=cv2.INTER_AREA)
        cells.append(label(cell, lab))
    cell_h = max(c.shape[0] for c in cells)
    sheet = np.full((rows * (cell_h + pad) + pad, cols * (cell_w + pad) + pad, 3), 245, np.uint8)
    for i, c in enumerate(cells):
        r, q = divmod(i, cols)
        y = pad + r * (cell_h + pad)
        x = pad + q * (cell_w + pad)
        sheet[y:y + c.shape[0], x:x + c.shape[1]] = c
    return sheet

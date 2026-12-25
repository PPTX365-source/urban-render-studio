"""前后对比拼版与「AI 概念示意」标注。

用法：
  py compare.py --before 现状.png --after 效果图1.png 效果图2.png --out output/compare --title "咸阳彩虹厂"
      → compare_01.png、compare_02.png（左现状 / 右效果图，顶部标题）；目录内已有编号时自动顺延
  py compare.py --stamp 效果图.png --out output/stamped
      → 同名文件，右下角加「AI 概念示意，非测绘/施工依据」
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import imread, imwrite, ensure_dir, label  # noqa: E402

STAMP = "AI 概念示意 · 非测绘/施工依据"


def fit_height(img, height):
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * height / h), height), interpolation=cv2.INTER_AREA if height < h else cv2.INTER_CUBIC)


def side_by_side(before, after, title, height=1080):
    before = label(fit_height(before, height), "现状")
    after = label(fit_height(after, height), "效果图 · AI 概念示意")
    gap = np.full((height, 16, 3), 255, np.uint8)
    body = np.hstack([before, gap, after])
    header_h = 72
    header = np.full((header_h, body.shape[1], 3), 255, np.uint8)
    header = label(header, title, size=30, margin=16, color=(30, 30, 30, 255), bg=(255, 255, 255, 0))
    return np.vstack([header, body])


def stamp(img):
    h, w = img.shape[:2]
    try:
        from PIL import Image, ImageDraw  # noqa: WPS433

        from common import _get_font  # noqa: WPS433

        font = _get_font(max(16, w // 70))
        if font is None:
            raise ImportError
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil, "RGBA")
        bbox = draw.textbbox((0, 0), STAMP, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        margin = max(12, w // 80)
        x, y = w - tw - margin, h - th - margin
        draw.rounded_rectangle([x - 10, y - 6, x + tw + 10, y + th + 10], radius=6, fill=(0, 0, 0, 140))
        draw.text((x, y), STAMP, font=font, fill=(255, 255, 255, 230))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except ImportError:
        out = img.copy()
        cv2.rectangle(out, (w - 20 * 12 // 2 - 30, h - 44), (w - 10, h - 12), (0, 0, 0), -1)
        cv2.putText(out, "AI CONCEPT - NOT FOR CONSTRUCTION", (w - 20 * 12 // 2 - 24, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return out


def main():
    ap = argparse.ArgumentParser(description="前后对比拼版 / AI 标注")
    ap.add_argument("--before")
    ap.add_argument("--after", nargs="*", default=[])
    ap.add_argument("--stamp", help="只给这张图加 AI 标注")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="城市更新 · 前后对比")
    args = ap.parse_args()

    ensure_dir(args.out)
    if args.stamp:
        img = imread(args.stamp)
        if img is None:
            raise SystemExit("读取失败：" + args.stamp)
        dst = os.path.join(args.out, os.path.basename(args.stamp))
        imwrite(dst, stamp(img), [cv2.IMWRITE_PNG_COMPRESSION, 3])
        print(dst)
        return

    if not args.before or not args.after:
        raise SystemExit("需要 --before 和至少一张 --after")
    before = imread(args.before)
    if before is None:
        raise SystemExit("读取失败：" + args.before)
    outs = []
    existing = len([f for f in os.listdir(args.out) if f.startswith("compare_") and f.endswith(".png")]) if os.path.isdir(args.out) else 0
    for i, p in enumerate(args.after, 1 + existing):
        after = imread(p)
        if after is None:
            print("跳过（读取失败）：" + p, file=sys.stderr)
            continue
        dst = os.path.join(args.out, f"compare_{i:02d}.png")
        imwrite(dst, side_by_side(before, after, args.title), [cv2.IMWRITE_PNG_COMPRESSION, 3])
        outs.append(dst)
    print("\n".join(outs))


if __name__ == "__main__":
    main()

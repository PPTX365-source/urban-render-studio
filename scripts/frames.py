"""视频截帧：yt-dlp 下载 + 抽帧 + 场景变化打分 + 感知哈希去重 + 时间码 + 预览拼图。

用法：
  py frames.py --source BV1w6CKBaEmE --out output/frames                 # 自动抽帧打分
  py frames.py --source https://www.bilibili.com/video/BVxxx --out output/frames --timecodes 01:54,02:10
  py frames.py --source D:/视频/厂区航拍.mp4 --out output/frames
  py frames.py --source ./我的截帧目录 --out output/frames                  # 直接登记已有图片

产物：frames/frame_001_01m54s.png、frames.json（路径/时间码/场景分）、frames_preview.png
"""
import argparse
import getpass
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import imread, imwrite, contact_sheet, dhash, ensure_dir, hamming, parse_timecode, timecode  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def download(source, out_dir):
    if not source or "\r" in source or "\n" in source:
        raise ValueError("请提供单行视频地址或 BV 号。")
    url = source if source.startswith("http") else f"https://www.bilibili.com/video/{source}"
    dst = os.path.join(out_dir, "video.mp4")
    cmd = [
        sys.executable, "-X", "utf8", "-m", "yt_dlp", "--batch-file", "-",
        "--no-write-info-json", "--no-embed-info-json", "--no-embed-metadata",
        "--newline", "--progress-delta", "1", "--progress-template", "pct=%(progress._percent_str)s",
        "-f", "bv*[height<=1080][ext=mp4]+ba/b[height<=1080]/b",
        "--merge-output-format", "mp4", "-o", dst,
    ]
    # 签名链接只走标准输入。下载器的日志和异常可能包含完整地址，只转发数字进度。
    hint = "请检查网络、链接有效期和 FFmpeg 安装。"
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as proc:
        try:
            with proc.stdin:
                proc.stdin.write(url + "\n")
        except BrokenPipeError:
            pass  # 下载器提前退出，继续读取错误类型和退出码。
        for line in proc.stdout:
            progress = re.fullmatch(r"pct=\s*([0-9]{1,3}(?:\.[0-9]+)?%)", line.strip())
            if progress:
                print(f"视频下载 {progress[1]}", file=sys.stderr, flush=True)
            elif "No module named yt_dlp" in line:
                hint = "请安装 yt-dlp。"
            elif "HTTP Error 401" in line or "HTTP Error 403" in line:
                hint = "请检查访问权限或更新临时链接。"
        if proc.wait():
            raise RuntimeError(f"视频下载失败（退出码 {proc.returncode}）。{hint}")
    return dst


def scan(video_path, sample_fps=1.0):
    """第一遍：低分辨率扫描，记录每个采样帧的 (秒, 场景变化分)。"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps / sample_fps)))
    samples, prev, idx = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            score = 0.0 if prev is None else float(np.abs(small - prev).mean() / 255.0)
            samples.append({"sec": idx / fps, "score": score})
            prev = small
        idx += 1
    cap.release()
    return samples, fps


def select(samples, scene_thr=0.06, max_frames=40):
    """场景变化明显的帧 + 均匀覆盖的帧，按场景分截断到 max_frames。"""
    if not samples:
        return []
    scores = np.array([s["score"] for s in samples])
    thr = max(scene_thr, float(np.percentile(scores, 60)) if len(scores) > 5 else 0.0)
    keep = {i for i, s in enumerate(samples) if s["score"] >= thr}
    evenly = np.linspace(0, len(samples) - 1, min(max_frames, len(samples))).round().astype(int)
    keep |= set(evenly.tolist())
    keep = sorted(keep, key=lambda i: -samples[i]["score"])[:max_frames]
    return sorted(keep)


def grab(video_path, seconds_list):
    """第二遍：按时间点精确取帧。"""
    cap = cv2.VideoCapture(video_path)
    out = []
    for sec in seconds_list:
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
        ok, img = cap.read()
        if ok:
            out.append(img)
    cap.release()
    return out


def register_images(source_dir, out_dir):
    """已有图片目录：复制登记为素材。"""
    frames = []
    for name in sorted(os.listdir(source_dir)):
        if not name.lower().endswith(IMG_EXT):
            continue
        img = imread(os.path.join(source_dir, name))
        if img is None:
            continue
        dst = os.path.join(out_dir, name)
        imwrite(dst, img)
        frames.append({"file": os.path.abspath(dst), "timecode": "", "score": None, "source": os.path.join(source_dir, name)})
    return frames


def main():
    ap = argparse.ArgumentParser(description="视频截帧 + 场景打分 + 去重 + 预览拼图")
    ap.add_argument("--source", required=True, help="B 站 BV 号 / URL / 本地视频 / 图片目录，临时链接用 - 从标准输入读取")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--timecodes", default="", help="指定时间码，逗号分隔，如 01:54,02:10；给了就跳过自动打分")
    ap.add_argument("--max-frames", type=int, default=40)
    ap.add_argument("--scene-thr", type=float, default=0.06, help="场景变化阈值（0~1），越大越严格")
    ap.add_argument("--sample-fps", type=float, default=1.0)
    args = ap.parse_args()
    if args.source == "-":
        args.source = getpass.getpass("视频地址（输入不回显）: ") if sys.stdin.isatty() else sys.stdin.readline().strip()
        if not args.source.startswith(("http://", "https://")):
            ap.error("请从标准输入提供一行 HTTP 或 HTTPS 视频地址。")

    frames_dir = ensure_dir(os.path.join(args.out, "frames"))
    records = []

    if os.path.isdir(args.source):
        records = register_images(args.source, frames_dir)
    else:
        try:
            video = args.source if os.path.isfile(args.source) else download(args.source, ensure_dir(args.out))
        except (ValueError, RuntimeError) as exc:
            ap.error(str(exc))
        if args.timecodes:
            secs = [parse_timecode(t) for t in args.timecodes.split(",") if t.strip()]
            imgs = grab(video, secs)
            candidates = [(s, None, im) for s, im in zip(secs, imgs)]
        else:
            samples, _ = scan(video, args.sample_fps)
            idx = select(samples, args.scene_thr, args.max_frames)
            secs = [samples[i]["sec"] for i in idx]
            scores = [samples[i]["score"] for i in idx]
            imgs = grab(video, secs)
            candidates = [(s, sc, im) for s, sc, im in zip(secs, scores, imgs)]

        hashes, kept_imgs, kept_labels = [], [], []
        for sec, score, img in candidates:
            h = dhash(img)
            if any(hamming(h, hh) <= 6 for hh in hashes):
                continue
            hashes.append(h)
            tc = timecode(sec)
            name = f"frame_{len(hashes):03d}_{tc.replace(':', 'm')}s.png"
            path = os.path.join(frames_dir, name)
            imwrite(path, img)
            records.append({"file": os.path.abspath(path), "timecode": tc, "sec": round(sec, 2), "score": None if score is None else round(float(score), 4)})
            kept_imgs.append(img)
            kept_labels.append(tc)

        if kept_imgs:
            preview = contact_sheet(kept_imgs, kept_labels, cols=min(4, len(kept_imgs)))
            imwrite(os.path.join(args.out, "frames_preview.png"), preview)

    with open(os.path.join(args.out, "frames.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(json.dumps({"frames": len(records), "out": os.path.abspath(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

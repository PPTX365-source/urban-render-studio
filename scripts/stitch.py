"""透视拼合：SIFT 特征 + RANSAC 单应 + 链式对齐 + 动态规划接缝 + 窄带羽化。

合并不是把图并排拼起来，而是按画面内容的透视关系对齐，得到更大区域视角的现状图像。

用法：
  py stitch.py --images a.png b.png c.png --out output/stitch          # 按给定顺序（相邻画面有重叠）
  py stitch.py --list selected_paths.json --out output/stitch             # JSON 数组或 frames.json 对象数组
  可选：--gain（重叠区亮度/对比度补偿，默认开）、--feather 15（接缝羽化像素）、--max-width 6000

产物：reality_panorama.png、metrics.json、summary.md
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import imread, imwrite, ensure_dir  # noqa: E402


def load_list(args):
    if args.list:
        with open(args.list, encoding="utf-8") as f:
            data = json.load(f)
        paths = []
        for item in data:
            paths.append(item if isinstance(item, str) else item.get("file") or item.get("path"))
        return paths
    return args.images


def match(img_a, img_b, sift, ratio=0.75):
    """返回 H（把 A 映射到 B 坐标）、内点数、重投影误差；失败返回 None。"""
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    kp_a, des_a = sift.detectAndCompute(gray_a, None)
    kp_b, des_b = sift.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None or len(kp_a) < 10 or len(kp_b) < 10:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    try:
        pairs = bf.knnMatch(des_a, des_b, k=2)
    except cv2.error:
        return None
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 8:
        return None
    src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        return None
    inliers = int(mask.sum())
    if inliers < 10:
        return None
    proj = cv2.perspectiveTransform(src, H).reshape(-1, 2)
    err = float(np.linalg.norm(proj - dst.reshape(-1, 2), axis=1)[mask.ravel() == 1].mean())
    return H, inliers, err


def chain_homographies(images):
    """每张图相对基准图（第 1 张）的单应矩阵；相邻失败时尝试直接与基准图匹配。"""
    sift = cv2.SIFT_create()
    to_ref = [np.eye(3)]
    report = [{"image": 0, "pair": None, "inliers": None, "reproj_error": None, "status": "基准图"}]
    for i in range(1, len(images)):
        H_i, pair, res = None, i - 1, None
        res = match(images[i], images[i - 1], sift)
        if res is not None:
            H_i = to_ref[i - 1] @ res[0]
        else:
            res = match(images[i], images[0], sift)
            pair = 0
            if res is not None:
                H_i = res[0]
        if H_i is None:
            report.append({"image": i, "pair": pair, "inliers": 0, "reproj_error": None, "status": "跳过：无足够重叠"})
            to_ref.append(None)
            continue
        report.append({"image": i, "pair": pair, "inliers": res[1], "reproj_error": round(res[2], 3), "status": "已对齐"})
        to_ref.append(H_i / H_i[2, 2])
    return to_ref, report


def canvas_transform(images, to_ref, max_width):
    """所有图变换后的公共画布：缩放 + 平移矩阵 T，使 H' = T @ H。"""
    all_pts = []
    for img, H in zip(images, to_ref):
        if H is None:
            continue
        h, w = img.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        all_pts.append(cv2.perspectiveTransform(corners, H).reshape(-1, 2))
    pts = np.vstack(all_pts)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    scale = min(1.0, max_width / max(x1 - x0, y1 - y0))
    T = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale], [0, 0, 1]], np.float64)
    size = (int(np.ceil((x1 - x0) * scale)) + 1, int(np.ceil((y1 - y0) * scale)) + 1)
    return T, size


def warp_all(images, to_ref, T, size):
    warped, masks = [], []
    for img, H in zip(images, to_ref):
        if H is None:
            continue
        M = T @ H
        warped.append(cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR))
        masks.append(cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, size, flags=cv2.INTER_NEAREST))
    return warped, masks


def gain_compensate(canvas, cmask, warped, wmask):
    """按重叠区统计量把新图的亮度/对比度对齐到画布。"""
    overlap = (cmask > 0) & (wmask > 0)
    if overlap.sum() < 1000:
        return warped
    out = warped.astype(np.float32)
    for c in range(3):
        src = warped[..., c][overlap].astype(np.float32)
        dst = canvas[..., c][overlap].astype(np.float32)
        s_mean, s_std = src.mean(), src.std() + 1e-6
        d_mean, d_std = dst.mean(), dst.std() + 1e-6
        factor = min(2.0, max(0.5, d_std / s_std))
        out[..., c] = (out[..., c] - s_mean) * factor + d_mean
    return np.clip(out, 0, 255).astype(np.uint8)


def dp_seam_alpha(canvas, cmask, warped, wmask, feather):
    """重叠区用动态规划找最优接缝，返回新图 alpha（0~1）。"""
    overlap = (cmask > 0) & (wmask > 0)
    alpha = ((wmask > 0) & (cmask == 0)).astype(np.float32)
    if overlap.sum() < 400:
        return alpha
    ys, xs = np.where(overlap)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a = canvas[y0:y1, x0:x1]
    b = warped[y0:y1, x0:x1]
    cost = np.abs(a.astype(np.float32) - b.astype(np.float32)).sum(axis=2)
    ga = cv2.Sobel(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0)
    gb = cv2.Sobel(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0)
    cost += 0.5 * np.abs(ga - gb)
    H_, W_ = cost.shape
    vertical = (x1 - x0) >= (y1 - y0)  # 横向重叠 → 竖向接缝

    if not vertical:
        cost = cost.T
        H_, W_ = W_, H_
    dp = cost[0].copy()
    back = np.zeros((H_, W_), np.int32)
    for y in range(1, H_):
        left = np.concatenate(([np.inf], dp[:-1]))
        right = np.concatenate((dp[1:], [np.inf]))
        choices = np.stack([left, dp, right])
        pick = choices.argmin(axis=0)
        back[y] = pick - 1
        dp = cost[y] + choices.min(axis=0)
    seam = np.zeros(H_, np.int32)
    seam[-1] = int(dp.argmin())
    for y in range(H_ - 2, -1, -1):
        seam[y] = int(np.clip(seam[y + 1] + back[y + 1, seam[y + 1]], 0, W_ - 1))

    # 判断新图在哪一侧：用各自独占区域的重心
    def center(mask):
        yy, xx = np.where(mask)
        return (xx.mean(), yy.mean()) if len(xx) else None

    c_canvas = center((cmask > 0) & (wmask == 0))
    c_warped = center((wmask > 0) & (cmask == 0))
    if vertical:
        new_is_right = True if c_warped is None or c_canvas is None else c_warped[0] > c_canvas[0]
        grid = np.tile(np.arange(W_), (H_, 1))
        take = grid > seam[:, None] if new_is_right else grid < seam[:, None]
    else:
        new_is_bottom = True if c_warped is None or c_canvas is None else c_warped[1] > c_canvas[1]
        grid = np.tile(np.arange(W_)[:, None], (1, H_))  # 转置后 W_ 为原图行数，seam 长度 H_ 为原图列数
        take = grid > seam[None, :] if new_is_bottom else grid < seam[None, :]
    region = alpha[y0:y1, x0:x1]
    region[overlap[y0:y1, x0:x1] & take] = 1.0
    blurred = cv2.GaussianBlur(alpha, (feather * 2 + 1, feather * 2 + 1), 0)
    blurred[(wmask == 0) | ((cmask == 0) & (wmask > 0))] = alpha[(wmask == 0) | ((cmask == 0) & (wmask > 0))]
    return blurred


def main():
    ap = argparse.ArgumentParser(description="SIFT+RANSAC 透视对齐 + DP 接缝拼合")
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--list", help="图片路径清单 JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gain", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--feather", type=int, default=15)
    ap.add_argument("--max-width", type=int, default=6000)
    args = ap.parse_args()

    paths = load_list(args)
    if len(paths) < 2:
        raise SystemExit("至少需要 2 张有重叠内容的图片")
    images = [imread(p) for p in paths]
    if any(im is None for im in images):
        raise SystemExit("有图片读取失败，请检查路径")
    ensure_dir(args.out)

    to_ref, report = chain_homographies(images)
    T, size = canvas_transform(images, to_ref, args.max_width)
    warped, masks = warp_all(images, to_ref, T, size)
    canvas = warped[0].copy()
    cmask = masks[0].copy()
    for wimg, wmask in zip(warped[1:], masks[1:]):
        if args.gain:
            wimg = gain_compensate(canvas, cmask, wimg, wmask)
        alpha = dp_seam_alpha(canvas, cmask, wimg, wmask, args.feather)[..., None]
        canvas = (canvas.astype(np.float32) * (1 - alpha) + wimg.astype(np.float32) * alpha).astype(np.uint8)
        cmask = cv2.bitwise_or(cmask, wmask)

    out_png = os.path.join(args.out, "reality_panorama.png")
    imwrite(out_png, canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    metrics = {
        "output": os.path.abspath(out_png),
        "size": {"w": int(canvas.shape[1]), "h": int(canvas.shape[0])},
        "used_images": sum(1 for r in report if r["status"] != "跳过：无足够重叠"),
        "total_images": len(paths),
        "pairs": report,
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    lines = ["# 现状拼合结果", "", f"- 成品：`reality_panorama.png`（{canvas.shape[1]}×{canvas.shape[0]}）",
             f"- 参与拼合：{metrics['used_images']} / {len(paths)} 张", "", "| 图序 | 对齐对象 | 内点数 | 重投影误差(px) | 状态 |", "|---|---|---|---|---|"]
    for r in report:
        lines.append(f"| {r['image'] + 1} | {'-' if r['pair'] is None else r['pair'] + 1} | {r['inliers'] or '-'} | {r['reproj_error'] if r['reproj_error'] is not None else '-'} | {r['status']} |")
    lines += ["", "> 重投影误差 < 1px 视为对齐良好；出现「跳过」表示该图与其他图没有足够重叠，应换素材或单独处理。"]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()

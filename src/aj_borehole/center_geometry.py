"""Connected-component and ring-fit proposals for the wall verifier."""

import cv2
import numpy as np


def _detect_component(frame, weighted=False):
    """质心法单帧检测（中央搜索窗内）。返回 dict 或 None。

    weighted=False：二值质心（曹 2017 口径，基线）；True：暗度加权重心
    （越黑权重越大，x1 替换件，仅换质心公式不换选域）。
    """
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(g, 5)
    H, W = g.shape
    xs0 = max(0, W // 2 - 120)
    ys0 = max(0, H // 2 - 120)
    roi = med[ys0:ys0 + 240, xs0:xs0 + 240]
    for method in ('otsu', 'perc2'):
        if method == 'otsu':
            thr, bw = cv2.threshold(roi, 0, 255,
                                    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            thr = int(thr)
        else:
            thr = max(20, int(np.percentile(roi, 2)))
            bw = (roi < thr).astype(np.uint8) * 255
        n, lbl, stats, cent = cv2.connectedComponentsWithStats(bw, 8)
        best = None
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 400 or area > 0.6 * W * H:
                continue
            r = float(np.sqrt(area / np.pi))
            if r < 15 or r > 70:
                continue
            x0 = int(stats[i, cv2.CC_STAT_LEFT])
            y0 = int(stats[i, cv2.CC_STAT_TOP])
            ww = int(stats[i, cv2.CC_STAT_WIDTH])
            hh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if (x0 <= 2 or y0 <= 2 or x0 + ww >= bw.shape[1] - 2
                    or y0 + hh >= bw.shape[0] - 2):
                continue
            d = float(np.hypot(cent[i][0] + xs0 - W / 2.0,
                               cent[i][1] + ys0 - H / 2.0))
            if best is None or d < best[0]:
                best = (d, i, r)
        if best is not None:
            _, i, r = best
            ys, xs = np.nonzero(lbl == i)
            if weighted:
                w = np.clip(thr - roi[ys, xs].astype(np.float32), 0, None) + 1.0
                cx = float((xs * w).sum() / w.sum()) + xs0
                cy = float((ys * w).sum() / w.sum()) + ys0
            else:
                cx = float(xs.mean()) + xs0
                cy = float(ys.mean()) + ys0
            return dict(cx=cx, cy=cy, r=r)
    return None


def edge_circle_center(frame, seed=None, n_ang=360, run=5, n_iter=3, rej=2.5):
    """暗边界内缘射线拟合（修复首选）。

    从种子中心向 360 方向射线，找首个"连续 run 像素 ≥ 0.5×环带参考亮度"
    的暗→亮过渡半径（与冻结 _visible_dark_edge 同判据的逐方位版），Kasa
    代数圆拟合＋2.5×MAD 剔野＋迭代重定心。孔壁环形内缘是真圆，拟合残差
    即自检（帧 1653：360 缘点 ±1.5px，两种子收敛同点）。
    返回 ((cx, cy), r_med, r_std, n_pts) 或 None。"""
    g = cv2.cvtColor(cv2.medianBlur(frame, 5), cv2.COLOR_BGR2GRAY) \
        .astype(np.float32)
    H, W = g.shape[:2]
    cx, cy = seed if seed is not None else (W / 2.0, H / 2.0)
    r_max = min(W, H) // 2 + 40
    P = None
    for _ in range(n_iter):
        th = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
        refs = []
        for t in th[::8]:
            for r in (120, 140, 160):
                ix = int(round(cx + r * np.cos(t)))
                iy = int(round(cy + r * np.sin(t)))
                if 0 <= ix < W and 0 <= iy < H:
                    refs.append(g[iy, ix])
        if not refs:
            return None
        thr = 0.5 * float(np.median(refs))
        pts = []
        for t in th:
            runc = 0
            for r in range(25, r_max):
                x = int(round(cx + r * np.cos(t)))
                y = int(round(cy + r * np.sin(t)))
                if not (0 <= x < W and 0 <= y < H):
                    break
                runc = runc + 1 if g[y, x] >= thr else 0
                if runc >= run:
                    pts.append((cx + (r - run + 1) * np.cos(t),
                                cy + (r - run + 1) * np.sin(t)))
                    break
        if len(pts) < 60:
            return None
        P = np.array(pts)
        for _ in range(3):
            xs, ys = P[:, 0], P[:, 1]
            Sx, Sy = float(xs.mean()), float(ys.mean())
            u, v = xs - Sx, ys - Sy
            Suu, Svv, Suv = (u * u).sum(), (v * v).sum(), (u * v).sum()
            b1 = 0.5 * ((u ** 3).sum() + (u * v * v).sum())
            b2 = 0.5 * ((v ** 3).sum() + (v * u * u).sum())
            det = Suu * Svv - Suv * Suv
            if abs(det) < 1e-9:
                return None
            cx = (b1 * Svv - b2 * Suv) / det + Sx
            cy = (Suu * b2 - Suv * b1) / det + Sy
            rr = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
            med = float(np.median(rr))
            mad = float(np.median(np.abs(rr - med))) + 1e-6
            P = P[np.abs(rr - med) < rej * mad]
        if len(P) < 60:
            return None
    rr = np.sqrt((P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2)
    return (float(cx), float(cy)), float(np.median(rr)), float(np.std(rr)), \
        len(P), P

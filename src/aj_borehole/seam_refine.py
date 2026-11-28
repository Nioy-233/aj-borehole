"""Estimate and apply bounded, mask-aware seam translations."""
import numpy as np
import cv2

CTRL_ABS = 0.78


CLAMP_DY, CLAMP_DX = 4.0, 6.0
DY_WIN, DX_WIN = 8, 24


def _gray(s):
    return np.asarray(s, np.float32).mean(axis=2)


def ncc_surface(A, mA, B, mB, dy, dx_win):
    """A 与"内容上移 dy 行后的 B"的掩码环形 NCC(dx) 曲线（FFT 沿列）。
    约定 A[y,x] ↔ B[y+dy,x+dx]。行移不循环，越界行剔除。"""
    d0, W = A.shape
    a0 = np.where(mA > 0.5, A, 0.0)
    b = np.empty_like(B)
    mb = np.zeros_like(mB)
    if dy >= 0:
        b[:d0 - dy] = B[dy:]
        mb[:d0 - dy] = mB[dy:] > 0.5
    else:
        b[-dy:] = B[:d0 + dy]
        mb[-dy:] = mB[:d0 + dy] > 0.5
    b0 = np.where(mb, b, 0.0)

    def F(x):
        return np.fft.rfft(x, axis=1)

    def corr(X, Y):
        return np.fft.irfft(np.conj(X) * Y, n=W, axis=1).sum(axis=0)

    Fa, Fb = F(a0), F(b0)
    Fma = F((mA > 0.5).astype(np.float32))
    Fmb = F(mb.astype(np.float32))
    Fa2, Fb2 = F(a0 * a0), F(b0 * b0)
    S_ab, S_a, S_b = corr(Fa, Fb), corr(Fa, Fmb), corr(Fma, Fb)
    S_aa, S_bb = corr(Fa2, Fmb), corr(Fma, Fb2)
    N = np.maximum(corr(Fma, Fmb), 1e-6)
    num = S_ab - S_a * S_b / N
    den = np.sqrt(np.maximum(S_aa - S_a * S_a / N, 0.0)
                  * np.maximum(S_bb - S_b * S_b / N, 0.0)) + 1e-9
    ncc = num / den
    ncc[N < 0.3 * a0.size] = -1.0
    idx = [(q % W) for q in range(-dx_win, dx_win + 1)]
    sup = float(N[0] / a0.size)
    return np.asarray(ncc[idx]), sup


def best_shift(A, mA, B, mB, dy_win=DY_WIN, dx_win=DX_WIN, min_sup=0.35):
    """整缝最优 (dy,dx)：逐 dy 扫 NCC(dx) 曲线取全局峰，抛物线亚像素。"""
    best = None
    for dy in range(-dy_win, dy_win + 1):
        vals, sup = ncc_surface(A, mA, B, mB, dy, dx_win)
        if sup < min_sup:
            continue
        bi = int(np.argmax(vals))
        if best is None or vals[bi] > best[2]:
            best = (dy, bi, float(vals[bi]), sup)
    if best is None:
        return None
    dy_i, dxi, ncc_peak, sup = best
    col_vals = {}
    for dy in range(max(-dy_win, dy_i - 1), min(dy_win, dy_i + 1) + 1):
        vals, _s = ncc_surface(A, mA, B, mB, dy, dx_win)
        col_vals[dy] = float(vals[min(len(vals) - 1, dxi)])
    dy_f, dx_f = float(dy_i), float(dxi)
    if dy_i - 1 in col_vals and dy_i + 1 in col_vals:
        y0, y1, y2 = col_vals[dy_i - 1], col_vals[dy_i], col_vals[dy_i + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-9:
            dy_f = dy_i + 0.5 * (y0 - y2) / den
    vals_c, _ = ncc_surface(A, mA, B, mB, dy_i, dx_win)
    if 0 < dxi < len(vals_c) - 1:
        x0, x1, x2 = float(vals_c[dxi - 1]), float(vals_c[dxi]), \
            float(vals_c[dxi + 1])
        den = x0 - 2 * x1 + x2
        if abs(den) > 1e-9:
            dx_f = (dxi - dx_win) + 0.5 * (x0 - x2) / den
    vals0, _ = ncc_surface(A, mA, B, mB, 0, dx_win)
    return dict(dy=round(float(dy_f), 2), dx=round(float(dx_f), 2),
                ncc=round(float(ncc_peak), 3),
                sup=round(float(sup), 3), ncc0=round(float(np.max(vals0)), 3))


def pair_gain(A, mA, B, mB):
    """成对标量增益（x15 同式）：重叠区双方有效像素中位数比。"""
    sel = (mA > 0.5) & (mB > 0.5) & (B > 15)
    if int(sel.sum()) < 100 or float(np.median(B[sel])) < 1e-3:
        return 1.0
    return float(np.clip(np.median(A[sel]) / np.median(B[sel]), 0.5, 2.0))


def resid_at(A, mA, B, mB, dy, dx, gain=1.0):
    """mean|A − gain·shift(B)|（双方有效像素），与 best_shift 同一位移约定。"""
    d0 = A.shape[0]
    di, dj = int(round(dy)), int(round(dx))
    if abs(di) >= d0:
        return None
    b = np.roll(np.where(mB > 0.5, B * gain, 0.0), -dj, axis=1)
    mb = np.roll(mB > 0.5, -dj, axis=1)
    if di >= 0:
        a = np.where(mA > 0.5, A, 0.0)[:d0 - di] if di else \
            np.where(mA > 0.5, A, 0.0)
        ma = (mA > 0.5)[:d0 - di] if di else (mA > 0.5)
        bb, mbb = b[di:], mb[di:]
    else:
        a = np.where(mA > 0.5, A, 0.0)[-di:]
        ma = (mA > 0.5)[-di:]
        bb, mbb = b[:di], mb[:di]
    sel = ma & mbb
    if sel.sum() < 50:
        return None
    return float(np.abs(a - bb)[sel].mean())


def seam_pair(strips, masks, k, j, d0):
    A = _gray(strips[k][:d0])
    B = _gray(strips[j][strips[j].shape[0] - d0:])
    mA = np.asarray(masks[k], np.float32)[:d0]
    mB = np.asarray(masks[j], np.float32)[strips[j].shape[0] - d0:]
    return A, mA, B, mB


def find_peaks(strips, masks, kf_idx, kf_off):
    """Measure seam correlation peaks before applying any confidence threshold."""
    return [best_shift(*seam_pair(strips, masks, k, j, d0))
            for k, j, (d0, _) in zip(kf_idx, kf_idx[1:], kf_off[1:])]


def estimate_corrections(strips, masks, kf_idx, kf_off, ctrl_abs=CTRL_ABS, *, peaks=None):
    """Apply the correlation threshold and residual check to each seam proposal."""
    if peaks is None:
        peaks = find_peaks(strips, masks, kf_idx, kf_off)
    corrections, log = [], []
    for m in range(len(kf_idx) - 1):
        k, j = kf_idx[m], kf_idx[m + 1]
        d0 = kf_off[m + 1][0]
        r = peaks[m]
        if r is None:
            corrections.append(None)
            log.append(dict(seam=m, k=k, j=j, d0=d0, used=None))
            continue
        info = dict(dy=r['dy'], dx=r['dx'], ncc=r['ncc'], ncc0=r['ncc0'])
        used = None
        if r['ncc'] >= ctrl_abs:
            A, mA, B, mB = seam_pair(strips, masks, k, j, d0)
            g = pair_gain(A, mA, B, mB)
            r0 = resid_at(A, mA, B, mB, 0, 0, gain=g)
            r1 = resid_at(A, mA, B, mB, r['dy'], r['dx'], gain=g)
            if r1 is not None and r0 is not None and r1 <= r0:
                used = (float(np.clip(r['dy'], -CLAMP_DY, CLAMP_DY)),
                        float(np.clip(r['dx'], -CLAMP_DX, CLAMP_DX)))
        corrections.append(used)
        info['used'] = used
        log.append(dict(seam=m, k=k, j=j, d0=d0, **info))
    return corrections, log


def estimate_corrections_phase(strips, masks, kf_idx, kf_off,
                               ctrl_abs=CTRL_ABS):
    """Estimate bounded seam translations with masked phase correlation."""
    corrections, log = [], []
    for m in range(len(kf_idx) - 1):
        k, j = kf_idx[m], kf_idx[m + 1]
        d0 = kf_off[m + 1][0]
        A, mA, B, mB = seam_pair(strips, masks, k, j, d0)
        d0h, W = A.shape
        win = np.hanning(W).astype(np.float32)
        a = np.where(mA > 0.5, A, 0.0) * win[None, :]
        b = np.where(mB > 0.5, B, 0.0) * win[None, :]
        fa = np.fft.rfft2(a)
        fb = np.fft.rfft2(b)
        cross = np.conj(fa) * fb
        pc = np.abs(np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-9),
                                  s=(d0h, W)))
        best = (-1.0, 0, 0)
        for dy in range(-DY_WIN, DY_WIN + 1):
            for dx in range(-DX_WIN, DX_WIN + 1):
                v = float(pc[dy % d0h, dx % W])
                if v > best[0]:
                    best = (v, dy, dx)
        v0, dy_i, dx_i = best
        dy_f, dx_f = float(dy_i), float(dx_i)
        den = (float(pc[(dy_i - 1) % d0h, dx_i % W])
               - 2 * float(pc[dy_i % d0h, dx_i % W])
               + float(pc[(dy_i + 1) % d0h, dx_i % W]))
        if abs(den) > 1e-9:
            dy_f = dy_i + 0.5 * (float(pc[(dy_i - 1) % d0h, dx_i % W])
                                 - float(pc[(dy_i + 1) % d0h, dx_i % W])) / den
        den = (float(pc[dy_i % d0h, (dx_i - 1) % W])
               - 2 * float(pc[dy_i % d0h, dx_i % W])
               + float(pc[dy_i % d0h, (dx_i + 1) % W]))
        if abs(den) > 1e-9:
            dx_f = dx_i + 0.5 * (float(pc[dy_i % d0h, (dx_i - 1) % W])
                                 - float(pc[dy_i % d0h, (dx_i + 1) % W])) / den
        info = dict(phase_peak=round(v0, 4), dy=round(dy_f, 2),
                    dx=round(dx_f, 2))
        used = None
        vals, _sup = ncc_surface(A, mA, B, mB, int(round(dy_f)), DX_WIN)
        i_dx = min(max(int(round(dx_f)) + DX_WIN, 0), len(vals) - 1)
        ncc_at = float(vals[i_dx])
        info['ncc_at_phase'] = round(ncc_at, 3)
        if ncc_at >= ctrl_abs:
            g = pair_gain(A, mA, B, mB)
            r0 = resid_at(A, mA, B, mB, 0, 0, gain=g)
            r1 = resid_at(A, mA, B, mB, dy_f, dx_f, gain=g)
            if r1 is not None and r0 is not None and r1 <= r0:
                used = (float(np.clip(dy_f, -CLAMP_DY, CLAMP_DY)),
                        float(np.clip(dx_f, -CLAMP_DX, CLAMP_DX)))
        corrections.append(used)
        info['used'] = used
        log.append(dict(seam=m, k=k, j=j, d0=d0, **info))
    return corrections, log


def apply_corrections(strips, masks, kf_idx, kf_off, corrections, gate_fn):
    """施加修正（v2）：dy 整数部分并回 d0（全景高度诚实），小数余量与 dx
    亚像素预移位；逐缝过 gate_fn 复验，不过整体拒绝。返回 (ks, km, offs, used)。
    来自 stitch_adv.apply_frac_shift 的预移位（环形边界，与融合 roll 同口径）。"""
    from .fusion import apply_frac_shift
    ks = [strips[j] for j in kf_idx]
    km = [masks[j] for j in kf_idx]
    offs = [tuple(o) for o in kf_off]
    used = []
    for m, c in enumerate(corrections):
        if c is None:
            used.append(None)
            continue
        dy, dx = float(c[0]), float(c[1])
        d0_old = offs[m + 1][0]
        # Matching A(y) to B(y + dy) gives a placement shift of -dy.
        d0_new = int(np.clip(d0_old - round(dy), 8, ks[m + 1].shape[0] - 2))


        f0 = dy + (d0_new - d0_old)
        if gate_fn is not None and not gate_fn(m, d0_new, int(round(dx))):
            used.append(None)
            continue
        if abs(f0) > 0.15 or abs(dx) > 0.15:
            ks[m + 1], km[m + 1] = apply_frac_shift(ks[m + 1], km[m + 1],
                                                    f0, dx)
        offs[m + 1] = (d0_new, offs[m + 1][1])
        used.append((round(dy, 2), round(dx, 2), d0_old, d0_new))
    return ks, km, offs, used

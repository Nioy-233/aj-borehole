"""Masked pairwise row correlation and measured advancement."""

import numpy as np


def _gray(s):
    return np.asarray(s, np.float32).mean(axis=2)


DEPTH_BANDS = ((4, 10), (14, 10), (24, 10), (34, 10))


def band_ncc_at(A, mA, B, mB, y0, h, t0):
    """Evaluate masked normalized correlation at a row and zero angular offset."""
    a = _gray(A)[y0:y0 + h]
    ma = np.asarray(mA, np.float32)[y0:y0 + h] > 0.5
    b = _gray(B)[t0:t0 + h]
    mb = np.asarray(mB, np.float32)[t0:t0 + h] > 0.5
    a0 = np.where(ma, a, 0.0)
    b0 = np.where(mb, b, 0.0)
    W = a.shape[1]

    def F(x):
        return np.fft.rfft(x, axis=1)

    def corr(X, Y):
        return np.fft.irfft(np.conj(X) * Y, n=W, axis=1).sum(axis=0)

    Fa, Fb = F(a0), F(b0)
    Fma, Fmb = F(ma.astype(np.float32)), F(mb.astype(np.float32))
    Fa2, Fb2 = F(a0 * a0), F(b0 * b0)
    S_ab, S_a, S_b = corr(Fa, Fb), corr(Fa, Fmb), corr(Fma, Fb)
    S_aa, S_bb = corr(Fa2, Fmb), corr(Fma, Fb2)
    N = np.maximum(corr(Fma, Fmb), 1e-6)
    num = S_ab - S_a * S_b / N
    den = np.sqrt(np.maximum(S_aa - S_a * S_a / N, 0.0)
                  * np.maximum(S_bb - S_b * S_b / N, 0.0)) + 1e-9
    ncc = num / den
    if (N < 0.3 * a.size).any():
        return -1.0
    return float(ncc[0])


def band_best_shift(A, mA, B, mB, y0, h):
    """Find the best axial row offset across a bounded angular search."""
    best = None
    for t0 in range(0, B.shape[0] - h + 1):
        a = _gray(A)[y0:y0 + h]
        ma = np.asarray(mA, np.float32)[y0:y0 + h] > 0.5
        b = _gray(B)[t0:t0 + h]
        mb = np.asarray(mB, np.float32)[t0:t0 + h] > 0.5
        a0 = np.where(ma, a, 0.0)
        b0 = np.where(mb, b, 0.0)
        W = a.shape[1]

        def F(x):
            return np.fft.rfft(x, axis=1)

        def corr(X, Y):
            return np.fft.irfft(np.conj(X) * Y, n=W, axis=1).sum(axis=0)

        Fa, Fb = F(a0), F(b0)
        Fma, Fmb = F(ma.astype(np.float32)), F(mb.astype(np.float32))
        Fa2, Fb2 = F(a0 * a0), F(b0 * b0)
        S_ab, S_a, S_b = corr(Fa, Fb), corr(Fa, Fmb), corr(Fma, Fb)
        S_aa, S_bb = corr(Fa2, Fmb), corr(Fma, Fb2)
        N = np.maximum(corr(Fma, Fmb), 1e-6)
        num = S_ab - S_a * S_b / N
        den = np.sqrt(np.maximum(S_aa - S_a * S_a / N, 0.0)
                      * np.maximum(S_bb - S_b * S_b / N, 0.0)) + 1e-9
        ncc = num / den
        ncc[N < 0.3 * a.size] = -1.0
        idx = [(q % W) for q in range(-40, 41)]
        v = ncc[idx]
        b_ = int(np.argmax(v))
        if best is None or v[b_] > best[1]:
            best = (t0 - y0, float(v[b_]))
    return best


def measure_advance(strips, masks, bands=DEPTH_BANDS, min_ncc=0.7):
    """Return adjacent image-derived axial advancement and matching scores."""
    T = len(strips)
    adv = np.full(T, np.nan)
    adv_ncc = np.zeros(T)
    for k in range(T - 1):
        shs, ns = [], []
        for y0, h in bands:
            sh, n = band_best_shift(strips[k], masks[k], strips[k + 1],
                                    masks[k + 1], y0, h)
            if n > min_ncc:
                shs.append(sh)
                ns.append(n)
        if shs:
            adv[k + 1] = float(np.median(shs))
            adv_ncc[k + 1] = float(np.mean(ns))
    good = ~np.isnan(adv)
    if good.sum() >= 2:
        adv = np.interp(np.arange(T), np.arange(T)[good], adv[good])
    return adv, adv_ncc


def band_control(strips, masks, bands=DEPTH_BANDS):
    """Return the highest median correlation from deliberately displaced controls."""
    T = len(strips)
    best = 0.0
    for k, j in ((0, T - 1), (0, 3 * T // 4)):
        ns = []
        for y0, h in bands:
            t_bad = (y0 + 25) % max(strips[j].shape[0] - h, 1)
            ns.append(band_ncc_at(strips[k], masks[k], strips[j], masks[j],
                                  y0, h, t_bad))
        ns = [n for n in ns if n > -1]
        if ns:
            best = max(best, float(np.median(ns)))
    return best


def select_keyframes_depth(adv, adv_ncc, strips, masks, min_advance,
                           window=5, margin=0.03, verbose=True):
    """Select keyframes using axial advancement and pairwise correlation."""
    H = strips[0].shape[0]
    ctrl = band_control(strips, masks)
    kf_idx, kf_off, gate_info = [0], [], []
    k = 0
    T = len(strips)

    def gate_bands(a, b, d0):
        shift = H - d0
        ns = []
        for y0, h in DEPTH_BANDS:
            t0 = y0 + int(round(shift))
            if t0 + h > strips[b].shape[0]:
                continue
            ns.append(band_ncc_at(strips[a], masks[a], strips[b], masks[b],
                                  y0, h, t0))
        ns = [n for n in ns if n > -1]
        return float(np.median(ns)) if ns else -1.0

    while k < T - 1:
        i = k + 1
        cum = 0.0
        while i < T and (cum + adv[i]) < min_advance:
            cum += adv[i]
            i += 1
        if i >= T:
            break
        cand = [j for j in range(i, min(i + window, T))]
        j = max(cand, key=lambda q: adv_ncc[q])
        tried = []

        def _gate_try(jj):
            adv_kj = float(adv[k + 1:jj + 1].sum())
            d0 = max(8, min(int(round(H - adv_kj)), H - 2))
            return d0, gate_bands(k, jj, d0)

        d0, ncc = _gate_try(j)
        tried.append((int(j), round(ncc, 3)))
        passed = ncc >= ctrl + margin
        if not passed:
            while j > k + 1:
                j2 = (k + j) // 2
                d0, ncc = _gate_try(j2)
                tried.append((int(j2), round(ncc, 3)))
                if ncc >= ctrl + margin:
                    j = j2
                    passed = True
                    break
                j = j2
        kf_idx.append(int(j))
        kf_off.append((int(d0), 0))
        gate_info.append(dict(k=int(k), j=int(j), d0=int(d0), d1=0,
                              ncc=round(float(ncc), 3), control=round(ctrl, 3),
                              passed=bool(passed), tried=tried))
        if verbose:
            print('[dgate] seam %d->%d d0=%d ncc=%.3f (ctrl %.3f+%.2f) %s'
                  ' tried=%s'
                  % (k, j, d0, ncc, ctrl, margin,
                     'PASS' if passed else 'FAIL->hardcut', tried))
        k = j
    if verbose:
        print('[dgate] band control=%.3f, advance total %.0f rows'
              % (ctrl, np.nansum(adv)))
    return kf_idx, kf_off, gate_info

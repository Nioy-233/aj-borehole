"""Cylindrical strip placement, photometric fusion and image metrics."""

import cv2
import numpy as np


def strip_tops(offs, heights, pano_h):
    """Return top coordinates in a panorama with shallower strips at the bottom."""
    d0s = [o[0] for o in offs[1:]]
    tops, below = [], 0
    for k, h in enumerate(heights):
        tops.append(pano_h - below - h)
        if k + 1 < len(offs):
            below += h - d0s[k]
    return tops


def fuse_avg(strips, masks, offsets, seam_pass=None):
    """Fuse with mask-aware overlap averaging and a hard cut at rejected seams."""
    pano = strips[0].astype(np.float32).copy()
    pmask = np.asarray(masks[0], np.float32).copy()
    cum = 0
    resid = []
    hardcut = []
    for i in range(1, len(strips)):
        d0, d1 = offsets[i]
        d0 = max(1, min(int(d0), strips[i].shape[0] - 1, pano.shape[0] - 1))
        cum += int(d1)
        s = np.roll(strips[i], -cum, axis=1).astype(np.float32)
        m = np.roll(np.asarray(masks[i], np.float32), -cum, axis=1)
        if seam_pass is not None and not seam_pass[i - 1]:
            cut_a, cut_b = d0 - d0 // 2, d0 // 2
            pano = np.vstack([s[:-cut_b] if cut_b else s,
                              pano[cut_a:] if cut_a else pano])
            pmask = np.vstack([m[:-cut_b] if cut_b else m,
                               pmask[cut_a:] if cut_a else pmask])
            hardcut.append(i - 1)
            continue
        ov = d0
        pb, pt = pano[:ov], s[-ov:]
        mb, mt = pmask[:ov], m[-ov:]
        both = (mb > 0.5) & (mt > 0.5)
        if both.any():
            resid.append(float(np.abs(pb - pt).mean(axis=2)[both].mean()))
        ws = mb + mt
        blend = (pb * mb[:, :, None] + pt * mt[:, :, None]) / (ws[:, :, None] + 1e-6)
        ob = (mb > 0.5) & (mt <= 0.5)
        ot = (mt > 0.5) & (mb <= 0.5)
        blend[ob] = pb[ob]
        blend[ot] = pt[ot]
        pano = np.vstack([s[:-ov], blend, pano[ov:]])
        pmask = np.vstack([m[:-ov], np.maximum(mb, mt), pmask[ov:]])
    pano = np.clip(pano, 0, 255).astype(np.uint8)
    info = dict(method='overlap_average', n_strips=len(strips),
                panorama_height=int(pano.shape[0]),
                overlap_residual_mean=float(np.mean(resid)) if resid else 0.0,
                residual_per_seam=[round(float(x), 1) for x in resid],
                hardcut_seams=hardcut)
    return pano, pmask, info


def _gain_normalize(strips, masks):
    """逐条带标量增益归一化（BGR 手算 luma，无 cv2 依赖）。返回 float32 条带列表。"""
    means = []
    for s, m in zip(strips, masks):
        v = np.asarray(m) > 0.5
        if int(v.sum()) < 100:
            means.append(None)
            continue
        lum = (s[..., 0] * 0.114 + s[..., 1] * 0.587 + s[..., 2] * 0.299)
        means.append(float(lum[v].mean()))
    ok = [x for x in means if x is not None]
    target = float(np.median(ok)) if ok else None
    out = []
    for s, mu in zip(strips, means):
        if target and mu and 40.0 < mu < 220.0:
            gain = float(np.clip(target / mu, 0.6, 1.8))
            out.append(np.clip(s.astype(np.float32) * gain, 0, 255))
        else:
            out.append(s.astype(np.float32))
    return out


def sharpness_valid(pano, pmask):
    """有效区清晰度：掩码内拉普拉斯方差（过混合发糊会显著降低）。"""
    g = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    valid = np.asarray(pmask) > 0.5
    if not valid.any():
        return 0.0
    return float(lap[valid].var())


_EPS = 1e-6


def rowgain_profile(pb, pt, mb, mt, fade=20, lo=0.7, hi=1.4, sigma=3.0):
    """Estimate a clipped and smoothed row-wise luminance ratio over an overlap."""
    ov = pb.shape[0]
    lp = (pb[..., 0] * 0.114 + pb[..., 1] * 0.587 + pb[..., 2] * 0.299)
    lt = (pt[..., 0] * 0.114 + pt[..., 1] * 0.587 + pt[..., 2] * 0.299)
    sel = (mb > 0.5) & (mt > 0.5)
    ratio = np.full(ov, np.nan, np.float32)
    for y in range(ov):
        s_ = sel[y]
        if s_.sum() >= 60:
            mp = float(np.median(lp[y][s_]))
            mt_ = float(np.median(lt[y][s_]))
            if mt_ > 15:
                ratio[y] = mp / mt_
    ok = ~np.isnan(ratio)
    if ok.sum() < max(4, ov // 6):
        return None
    idx = np.arange(ov, dtype=np.float32)
    ratio = np.interp(idx, idx[ok], ratio[ok]).astype(np.float32)
    k = int(sigma * 3) | 1
    ratio = cv2.GaussianBlur(ratio.reshape(-1, 1), (1, k), sigma).ravel()
    ratio = np.clip(ratio, lo, hi).astype(np.float32)

    tail = np.linspace(1.0, ratio[0], fade, endpoint=False).astype(np.float32)
    return np.concatenate([tail, ratio])


def apply_frac_shift(strip, mask, f0, f1):
    """Apply fractional shifts with wrapping along the angular dimension."""
    if abs(f0) < 0.15 and abs(f1) < 0.15:
        return strip, mask
    H, W = strip.shape[:2]
    ys = np.arange(H, dtype=np.float32)[:, None] + float(f0)
    xs = np.arange(W, dtype=np.float32)[None, :] + float(f1)
    mapy = np.repeat(ys, W, axis=1)
    mapx = np.repeat(xs, H, axis=0)


    s2 = cv2.remap(strip, mapx, mapy, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_WRAP)
    m2 = np.clip(cv2.remap(np.asarray(mask, np.float32), mapx, mapy,
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP),
                 0, 1)
    return s2, m2


def fuse_narrow(strips, masks, offsets, feather=4, gain_ov=False,
                orig_masks=None, rowgain=False, rowgain_lo=0.7,
                rowgain_hi=1.4, pairgain=False,
                pairgain_lo=0.5, pairgain_hi=2.0, seam_pass=None):
    """Fuse observed strip samples with a narrow feather or hard cuts.

    Offsets contain overlap height and circumferential roll. A new strip is placed
    above the panorama. At each retained seam, the top of the overlap favors the
    new strip and the rest transitions to the preceding panorama. The original
    masks restrict residual measurements to jointly observed samples.

    pairgain=False normalizes brightness globally. pairgain=True estimates a
    seam-level scalar gain. pairgain='skip' uses the input luminance directly."""
    n = len(strips)
    if not pairgain:
        strips = _gain_normalize(strips, masks)
    pano = strips[0].astype(np.float32).copy()
    pmask = np.asarray(masks[0], np.float32).copy()
    pmask_orig = (np.asarray(orig_masks[0], np.float32) if orig_masks is not None
                  else pmask.copy())
    cum_d1 = 0
    residuals = []
    residuals_post = []
    pair_gains = []
    hardcut = []
    for i in range(1, n):
        d0, d1 = offsets[i]
        d0 = max(1, min(int(d0), strips[i].shape[0] - 1, pano.shape[0] - 1))
        cum_d1 += int(d1)
        s = np.roll(strips[i], -cum_d1, axis=1).astype(np.float32)
        m = np.roll(np.asarray(masks[i], np.float32), -cum_d1, axis=1)
        if seam_pass is not None and not seam_pass[i - 1]:
            cut_a, cut_b = d0 - d0 // 2, d0 // 2
            pano = np.vstack([s[:-cut_b] if cut_b else s,
                              pano[cut_a:] if cut_a else pano])
            pmask = np.vstack([m[:-cut_b] if cut_b else m,
                               pmask[cut_a:] if cut_a else pmask])
            if orig_masks is not None:
                mo = np.roll(np.asarray(orig_masks[i], np.float32),
                             -cum_d1, axis=1)
                pmask_orig = np.vstack([mo[:-cut_b] if cut_b else mo,
                                        pmask_orig[cut_a:] if cut_a
                                        else pmask_orig])
            hardcut.append(i - 1)
            continue
        ov = d0
        pb, pt = pano[:ov], s[-ov:]
        mb, mt = pmask[:ov], m[-ov:]
        both = (mb > 0.5) & (mt > 0.5)
        if orig_masks is not None:
            ob_ = np.roll(np.asarray(orig_masks[i], np.float32),
                          -cum_d1, axis=1)[-ov:] >= 0.5
            oa_ = pmask_orig[:ov] >= 0.5
            both_o = oa_ & ob_
        else:
            both_o = both
        if both_o.any():
            residuals.append(float(np.abs(pb - pt).mean(axis=2)[both_o].mean()))
        if pairgain and pairgain != 'skip' and int(both.sum()) >= 100:
            lp = (pb[..., 0] * 0.114 + pb[..., 1] * 0.587 + pb[..., 2] * 0.299)
            lt = (pt[..., 0] * 0.114 + pt[..., 1] * 0.587 + pt[..., 2] * 0.299)
            sel = both & (lt > 15)
            if int(sel.sum()) >= 100:
                mp_ = float(np.median(lp[sel]))
                mt_ = float(np.median(lt[sel]))
                if mt_ > 1e-3:
                    if pairgain == 'bil':


                        gr = float(np.sqrt(mp_ / mt_))
                        gp = 1.0 / gr
                        pano = np.clip(pano * float(np.clip(
                            gp, pairgain_lo, pairgain_hi)), 0, 255)
                        pb = pano[:ov]
                        g = float(np.clip(gr, pairgain_lo, pairgain_hi))
                    else:
                        g = float(np.clip(mp_ / mt_, pairgain_lo, pairgain_hi))
                    s = np.clip(s * g, 0, 255)
                    pt = s[-ov:]
                    pair_gains.append(round(g, 3))
        if rowgain:
            prof = rowgain_profile(pb, pt, mb, mt, lo=rowgain_lo,
                                   hi=rowgain_hi)
            if prof is not None:
                gain = np.ones(s.shape[0], np.float32)
                k_ = min(prof.shape[0], s.shape[0])
                gain[-k_:] = prof[-k_:]
                s = np.clip(s * gain[:, None, None], 0, 255)
                pt = s[-ov:]
        if gain_ov and both.sum() >= 100:
            lp = (pb[..., 0] * 0.114 + pb[..., 1] * 0.587 + pb[..., 2] * 0.299)
            lt = (pt[..., 0] * 0.114 + pt[..., 1] * 0.587 + pt[..., 2] * 0.299)
            sel = both & (lt > 50)
            if sel.sum() >= 100:
                rp = float(np.median(lp[sel]))
                rt = float(np.median(lt[sel]))
                if rt > 1e-3:
                    g = float(np.clip(rp / rt, 0.85, 1.18))
                    s = np.clip(s * g, 0, 255)
                    pt = s[-ov:]
        if both_o.any():
            residuals_post.append(
                float(np.abs(pb - pt).mean(axis=2)[both_o].mean()))

        alpha = np.clip(np.arange(ov, dtype=np.float32) /
                        max(feather, 1), 0.0, 1.0).reshape(-1, 1, 1)
        wa = alpha * mb[:, :, None]
        wb = (1.0 - alpha) * mt[:, :, None]
        blended = (pb * wa + pt * wb) / (wa + wb + _EPS)
        ob = (mb > 0.5) & (mt <= 0.5)
        ot = (mt > 0.5) & (mb <= 0.5)
        blended[ob] = pb[ob]
        blended[ot] = pt[ot]
        pano = np.vstack([s[:-ov], blended, pano[ov:]])
        pm = np.maximum(mb, mt)
        pmask = np.vstack([m[:-ov], pm, pmask[ov:]])
        if orig_masks is not None:
            mo = np.roll(np.asarray(orig_masks[i], np.float32),
                         -cum_d1, axis=1)
            pmask_orig = np.vstack([mo[:-ov],
                                    np.maximum(pmask_orig[:ov], mo[-ov:]),
                                    pmask_orig[ov:]])
    pano = np.clip(pano, 0, 255).astype(np.uint8)
    info = {'method': 'narrow_feather', 'feather': feather, 'gain_ov': gain_ov,
            'pairgain': pairgain, 'n_strips': n,
            'panorama_height': int(pano.shape[0]),
            'overlap_residual_mean': float(np.mean(residuals)) if residuals else 0.0,
            'residual_per_seam': [round(float(x), 1) for x in residuals],
            'residual_post_gain_mean': (float(np.mean(residuals_post))
                                        if residuals_post else 0.0),
            'residual_post_per_seam': [round(float(x), 1)
                                       for x in residuals_post],
            'pair_gains': pair_gains,
            'hardcut_seams': hardcut}
    return pano, pmask, info


def band_metrics(pano, pmask):
    """Count rows with strong brightness deviations from the local row profile.

    Use rows with over 60% valid samples and an absolute residual above 8 gray levels."""
    g = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = (pmask > 0.5).astype(np.float32)
    frac = valid.mean(axis=1)
    ssum = (g * valid).sum(axis=1)
    cnt = valid.sum(axis=1)
    rm = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.nan)
    ok = frac > 0.6
    series = np.where(ok, rm, np.nan)
    fill = np.nan_to_num(series, nan=0.0)
    weight = ok.astype(np.float32)
    kern = np.ones(15, np.float32) / 15
    smooth = np.convolve(fill * weight, kern, mode='same') / np.maximum(
        np.convolve(weight, kern, mode='same'), 1e-6)
    resid = np.abs(series - smooth)
    return int(np.nansum(resid > 8)), \
        (float(np.nanmax(resid)) if not np.all(np.isnan(resid)) else 0.0)


def col_band_metric(pano, pmask):
    """Measure the maximum column brightness deviation after local smoothing."""
    g = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = (pmask > 0.5).astype(np.float32)
    frac = valid.mean(axis=0)
    ssum = (g * valid).sum(axis=0)
    cnt = valid.sum(axis=0)
    cm = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.nan)
    ok = frac > 0.6
    fill = np.nan_to_num(cm, nan=0.0)
    weight = ok.astype(np.float32)
    kern = np.ones(31, np.float32) / 31
    smooth = np.convolve(fill * weight, kern, mode='same') / np.maximum(
        np.convolve(weight, kern, mode='same'), 1e-6)
    resid = np.abs(cm - smooth)
    resid[~ok] = 0.0
    return float(np.nanmax(resid)) if np.any(ok) else 0.0


def seam_rows(offsets, heights):
    """Return the start row of each overlap in the final panorama."""
    grows = [int(hh) - int(d0)
             for (d0, _d1), hh in zip(offsets[1:], heights[1:])]
    rows, tail = [0] * len(grows), 0
    for k in range(len(grows) - 1, -1, -1):
        tail += grows[k]
        rows[k] = tail
    return rows


def eval_pano(name, pano, pmask, offsets, heights, extra=None):
    band_n, band_max = band_metrics(pano, pmask)
    st = {
        'name': name,
        'pano_h': int(pano.shape[0]), 'pano_w': int(pano.shape[1]),
        'sharp': round(sharpness_valid(pano, pmask), 1),
        'uncovered': round(float((pmask < 0.05).mean()), 5),
        'band_rows': int(band_n), 'band_max_resid': round(float(band_max), 1),
        'col_band_max': round(col_band_metric(pano, pmask), 1),
        'seam_rows': seam_rows(offsets, heights),
    }
    if extra:
        st.update(extra)
    return st

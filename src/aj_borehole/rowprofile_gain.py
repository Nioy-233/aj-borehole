"""Two-pass luminance alignment in cylindrical output coordinates."""
import numpy as np
import cv2


def row_profile(pano, pmask, sigma=15.0):
    """Compute a mask-weighted, smoothed grayscale profile along panorama rows."""
    g = pano.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
    v = (pmask > 0.5).astype(np.float32)
    cnt = v.sum(axis=1)
    rm = np.where(cnt > 0, (g * v).sum(axis=1) / np.maximum(cnt, 1), np.nan)
    ok = cnt > 0
    idx = np.arange(len(rm))
    rm = np.interp(idx, idx[ok], rm[ok])
    k = int(sigma * 3) | 1
    return cv2.GaussianBlur(rm.reshape(-1, 1), (1, k), sigma).ravel()


def twopass_gains(ks, km, offs, seam_pass=None, lo=0.5, hi=2.0, sigma=15.0):
    """Fuse a provisional panorama and match each strip's row profile to its placed overlap."""
    from .fusion import fuse_narrow
    from .fusion import strip_tops
    heights = [s.shape[0] for s in ks]
    offs = [tuple(o) for o in offs]
    om = [np.asarray(m, np.float32).copy() for m in km]


    pano1, pmask1, _ = fuse_narrow(ks, km, list(offs), orig_masks=om,
                                   seam_pass=seam_pass, pairgain=False)
    R = row_profile(pano1, pmask1, sigma)


    tops = strip_tops(offs, heights, pano1.shape[0])
    ks2, km2 = [], []
    for i, (s_, m_) in enumerate(zip(ks, km)):
        g32 = s_.astype(np.float32)
        v = m_ > 0.5
        cnt = v.sum(axis=1)
        sm = np.where(cnt > 0, (g32.mean(axis=2) * v).sum(axis=1)
                      / np.maximum(cnt, 1), np.nan)
        ok = cnt > 5
        yy = np.arange(s_.shape[0])
        if ok.any():
            sm = np.interp(yy, yy[ok], sm[ok])
            sm = cv2.GaussianBlur(sm.reshape(-1, 1), (1, int(sigma * 3) | 1),
                                  sigma).ravel()
            h_pos = np.clip(tops[i] + yy, 0, len(R) - 1)
            gain = np.clip(R[h_pos] / np.maximum(sm, 1e-3), lo, hi).astype(
                np.float32)
        else:


            gain = np.ones(s_.shape[0], np.float32)
        ks2.append(np.clip(g32 * gain[:, None, None], 0, 255).astype(np.uint8))
        km2.append(m_)
    return ks2, km2

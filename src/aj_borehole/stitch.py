"""Run alignment, row-gain correction and fusion for a selected set of strips."""

import numpy as np

from .fusion import fuse_avg, fuse_narrow, eval_pano
from .rowprofile_gain import twopass_gains
from .seam_gate import DEPTH_BANDS, band_ncc_at
from .seam_refine import (CTRL_ABS, CLAMP_DY, CLAMP_DX, estimate_corrections,
                          apply_corrections, find_peaks)


def _gate_fn(prep, ks, km):
    """Recheck a proposed correction against the strip-level row correlation threshold."""
    ctrl = prep['control'] if prep['control'] else 0.563

    def _gate(m, d0_new, d1_new, _ks=ks, _km=km, _ctrl=ctrl):
        shift = _ks[m].shape[0] - d0_new
        bands = list(DEPTH_BANDS)
        if d0_new < 18:
            bands = [(1, 6), (7, 6), (max(1, d0_new - 8), 6)]
        ns = []
        for y0, hh in bands:
            t0 = y0 + int(round(shift))
            if t0 < 0 or t0 + hh > _ks[m + 1].shape[0] or y0 + hh > d0_new:
                continue
            ns.append(band_ncc_at(_ks[m], _km[m], _ks[m + 1],
                                  _km[m + 1], y0, hh, t0))
        ns = [n for n in ns if n > -1]
        return (float(np.median(ns)) if ns else -1.0) >= _ctrl + 0.03
    return _gate


def _estimate_nogate(kf_idx, kf_off, peaks):
    """Estimate a clipped correction from the best correlation peak."""
    corrections, log = [], []
    for m in range(len(kf_idx) - 1):
        k, j = kf_idx[m], kf_idx[m + 1]
        d0 = kf_off[m + 1][0]
        r = peaks[m]
        if r is None:
            corrections.append(None)
            log.append(dict(seam=m, k=k, j=j, d0=d0, used=None))
            continue
        used = (float(np.clip(r['dy'], -CLAMP_DY, CLAMP_DY)),
                float(np.clip(r['dx'], -CLAMP_DX, CLAMP_DX)))
        corrections.append(used)
        log.append(dict(seam=m, k=k, j=j, d0=d0, dy=r['dy'], dx=r['dx'],
                        ncc=r['ncc'], ncc0=r['ncc0'], used=used))
    return corrections, log


def all_seam_residual(ks, km, offs, om, seam_pass, info, feather=8,
                      fuse='narrow'):
    """Replay measured overlap differences on production geometry.

    Include observed hard-cut seams in the all-seam measure. An overlap with no
    joint pixels is missing. Check the replay against the residual reference
    recorded during fusion before reporting a checked aggregate."""
    n = len(ks)
    narrow = (fuse == 'narrow')
    pano = ks[0].astype(np.float32).copy()
    pmask = np.asarray(km[0], np.float32).copy()
    pmask_orig = np.asarray(om[0], np.float32).copy() if narrow else None
    cum_d1 = 0
    per, hard = [], []
    sup = []
    for i in range(1, n):
        d0, d1 = offs[i]
        d0 = max(1, min(int(d0), ks[i].shape[0] - 1, pano.shape[0] - 1))
        cum_d1 += int(d1)
        s = np.roll(ks[i], -cum_d1, axis=1).astype(np.float32)
        m = np.roll(np.asarray(km[i], np.float32), -cum_d1, axis=1)
        mo = np.roll(np.asarray(om[i], np.float32), -cum_d1, axis=1) \
            if narrow else None
        ov = d0
        pb, pt = pano[:ov], s[-ov:]
        mb, mt = pmask[:ov], m[-ov:]
        if narrow:
            both_o = (pmask_orig[:ov] >= 0.5) & (mo[-ov:] >= 0.5)
        else:
            both_o = (mb > 0.5) & (mt > 0.5)
        sup.append(int(both_o.sum()))
        per.append(float(np.abs(pb - pt).mean(axis=2)[both_o].mean())
                   if both_o.any() else None)
        is_hard = seam_pass is not None and not seam_pass[i - 1]
        hard.append(is_hard)
        if is_hard:
            cut_a, cut_b = d0 - d0 // 2, d0 // 2
            pano = np.vstack([s[:-cut_b] if cut_b else s,
                              pano[cut_a:] if cut_a else pano])
            pmask = np.vstack([m[:-cut_b] if cut_b else m,
                               pmask[cut_a:] if cut_a else pmask])
            if narrow:
                pmask_orig = np.vstack([mo[:-cut_b] if cut_b else mo,
                                        pmask_orig[cut_a:] if cut_a
                                        else pmask_orig])
            continue
        if narrow:
            alpha = np.clip(np.arange(ov, dtype=np.float32)
                            / max(feather, 1), 0.0, 1.0).reshape(-1, 1, 1)
            wa = alpha * mb[:, :, None]
            wb = (1.0 - alpha) * mt[:, :, None]
            blended = (pb * wa + pt * wb) / (wa + wb + 1e-6)
        else:
            ws = mb + mt
            blended = (pb * mb[:, :, None] + pt * mt[:, :, None]) \
                / (ws[:, :, None] + 1e-6)
        ob = (mb > 0.5) & (mt <= 0.5)
        ot = (mt > 0.5) & (mb <= 0.5)
        blended[ob] = pb[ob]
        blended[ot] = pt[ot]
        pano = np.vstack([s[:-ov], blended, pano[ov:]])
        pmask = np.vstack([m[:-ov], np.maximum(mb, mt), pmask[ov:]])
        if narrow:
            pmask_orig = np.vstack([mo[:-ov],
                                    np.maximum(pmask_orig[:ov], mo[-ov:]),
                                    pmask_orig[ov:]])
    vals = [v for v in per if v is not None]
    hv = [v for v, h in zip(per, hard) if h and v is not None]

    frozen = list(info.get('residual_per_seam') or [])
    j = 0
    ok = True
    for i in range(len(per)):
        if hard[i]:
            continue
        if j >= len(frozen) or per[i] is None \
                or abs(per[i] - frozen[j]) > 0.05:
            ok = False
            break
        j += 1
    if j != len(frozen):
        ok = False
    hard_seams_frozen = sorted(info.get('hardcut_seams') or [])
    mine_hard = sorted(i for i, h in enumerate(hard) if h)
    if hard_seams_frozen != mine_hard:
        ok = False
    out = dict(residual_all=round(float(np.mean(vals)), 2) if vals else None,
               residual_hardcut_mean=(round(float(np.mean(hv)), 2) if hv
                                      else None),
               n_hardcut=len(mine_hard),
               n_sampled_frozen=len(frozen),
               verified=bool(ok))


    zero_sup = [i for i, v in enumerate(sup) if v == 0]
    obs_idx = [i for i in range(len(per)) if not hard[i] and per[i] is not None]
    if obs_idx:
        j2 = 0
        ok2 = True
        for i in obs_idx:
            f2 = frozen[j2] if j2 < len(frozen) else None
            if j2 >= len(frozen) or per[i] is None or f2 is None \
                    or not (np.isfinite(per[i]) and np.isfinite(f2)) \
                    or abs(per[i] - f2) > 0.05:
                ok2 = False
                break
            j2 += 1
        if j2 != len(frozen) or hard_seams_frozen != mine_hard:
            ok2 = False
        out['observed_replay_verified'] = bool(ok2)
    else:
        out['observed_replay_verified'] = None
    out['support_per_seam'] = sup
    out['zero_support_seams'] = zero_sup
    if not ok:
        out['residual_all'] = None
        out['residual_hardcut_mean'] = None
    return out


def align_prepared(prep, refine='gate', ctrl_abs=CTRL_ABS, *, alignment_cache=None):
    """Return the same aligned arrays for any variants sharing the alignment rules."""
    strips, masks = prep['strips'], prep['masks']
    kf_idx, kf_off = prep['kf_idx'], [tuple(o) for o in prep['kf_off']]
    ks = [strips[j] for j in kf_idx]
    km = [masks[j] for j in kf_idx]
    offs = list(kf_off)
    est_log, used = None, None
    if refine == 'off':
        return ks, km, offs, est_log, used
    if refine not in {'gate', 'nogate'}:
        raise ValueError(refine)
    if alignment_cache is None:
        alignment_cache = {}
    peak_key = (id(prep), 'peaks')
    indices = list(range(len(ks)))
    if peak_key not in alignment_cache:
        alignment_cache[peak_key] = (prep, find_peaks(ks, km, indices, offs))
    _, peaks = alignment_cache[peak_key]
    if refine == 'gate':
        corrections, est_log = estimate_corrections(
            ks, km, indices, offs, ctrl_abs=ctrl_abs, peaks=peaks)
        ks, km, offs, used = apply_corrections(
            ks, km, indices, offs, corrections, _gate_fn(prep, ks, km))
    else:
        corrections, est_log = _estimate_nogate(indices, offs, peaks)
        ks, km, offs, used = apply_corrections(ks, km, indices, offs, corrections, None)
    return ks, km, offs, est_log, used


def stitch_v(prep, *, refine='gate', ctrl_abs=CTRL_ABS, gain='twopass',
             sigma=15.0, feather=8, fuse='narrow', alignment_cache=None):
    """Apply one ablation configuration, optionally reusing alignment for the same prep."""
    kf_idx, kf_off = prep['kf_idx'], [tuple(o) for o in prep['kf_off']]
    seam_pass = prep['seam_pass']
    if alignment_cache is None:
        alignment_cache = {}
    key = (id(prep), refine, ctrl_abs if refine == 'gate' else None)
    if key not in alignment_cache:
        alignment_cache[key] = (prep, align_prepared(prep, refine, ctrl_abs,
                                                    alignment_cache=alignment_cache))
    _, (ks, km, offs, est_log, used) = alignment_cache[key]
    om = [np.asarray(m, np.float32).copy() for m in km]
    if gain == 'twopass':
        ks, km = twopass_gains(ks, km, offs, seam_pass=seam_pass, sigma=sigma)
    heights = [s.shape[0] for s in ks]
    if fuse == 'avg':
        pano, pmask, info = fuse_avg(ks, km, offs, seam_pass=seam_pass)
    elif fuse == 'narrow':
        _pg = 'skip' if gain == 'twopass' else (True if gain == 'pair' else False)
        pano, pmask, info = fuse_narrow(
            ks, km, offs, gain_ov=False, orig_masks=om,
            rowgain=(gain == 'rowgain'), feather=feather,
            pairgain=_pg, seam_pass=seam_pass)
    else:
        raise ValueError(fuse)
    st = eval_pano('chain', pano, pmask, kf_off, heights)


    st['residual'] = round(info['overlap_residual_mean'], 2)
    _ares = all_seam_residual(ks, km, offs, om, seam_pass, info,
                              feather=feather, fuse=fuse)
    st['residual_all'] = _ares['residual_all']
    st['residual_hardcut_mean'] = _ares['residual_hardcut_mean']
    st['residual_n_hardcut'] = _ares['n_hardcut']
    st['residual_n_sampled_frozen'] = _ares['n_sampled_frozen']
    st['residual_all_verified'] = _ares['verified']


    st['residual_support_per_seam'] = _ares['support_per_seam']
    st['residual_zero_support_seams'] = _ares['zero_support_seams']
    st['residual_observed_replay_verified'] = _ares['observed_replay_verified']
    st['n_fallback_align'] = 0
    st['kf_idx'] = [int(x) for x in kf_idx]
    st['band'] = 'depth'
    if prep['adv_total'] is not None:
        st['advance_total'] = round(float(prep['adv_total']), 0)
    if seam_pass is not None:
        st['min_advance'] = 15
        st['control_level'] = prep['control']
        st['n_seams'] = len(seam_pass)
        st['n_gate_pass'] = sum(1 for p in seam_pass if p)
        st['n_gate_fail'] = st['n_seams'] - st['n_gate_pass']
    return dict(pano=pano, pmask=pmask, stats=st, info=info, est_log=est_log,
                used=used, heights=heights, ks=ks, km=km, offs=offs, om=om)


VARIANTS = {
    'B0': dict(refine='off', gain='none', fuse='avg', desc='Reference averaging'),
    'x19': dict(refine='gate', gain='none', fuse='avg', desc='Gated seam correction'),
    'x20': dict(refine='off', gain='twopass', fuse='avg', desc='Two-pass row brightness alignment'),
    'FULL': dict(refine='gate', gain='twopass', fuse='narrow', desc='Gated correction, row brightness alignment and narrow feather'),
    'FULL_avg': dict(refine='gate', gain='twopass', fuse='avg', desc='Full method with overlap averaging'),
    'B1': dict(refine='gate', gain='scalar', fuse='narrow', desc='Global strip scalar gain'),
    'B2a': dict(refine='gate', gain='pair', fuse='narrow', desc='Pairwise overlap scalar gain'),
    'B2b': dict(refine='gate', gain='rowgain', fuse='narrow', desc='Pairwise row brightness gain'),
    'NOGATE': dict(refine='nogate', gain='twopass', fuse='narrow', desc='Unfiltered seam correction'),
    'X26': dict(refine='gate', gain='twopass', fuse='narrow', desc='Station-folding reference'),
}

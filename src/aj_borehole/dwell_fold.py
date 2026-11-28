"""Detect stationary intervals and fold redundant keyframes in the station baseline."""
import numpy as np

from . import station_merge as sm
from .seam_gate import measure_advance


W = 12
CLIP = 2.0
TAU = 0.5
MIN_VOTES = 2
MIN_FRAMES = 10
MAX_GAP = 2
NCC_MIN = 0.5
TRIM_ADV = 2.5
TRIM_NEXT = 2.0
TAIL_WEAK = 1.5
E_MAX = 0.85


MIN_SEAMS = 3
MED_NEW = 2
MEAN_NEW = 4.0
EXT_LEFT_GAP = 5
EXT_LEFT_MAX = 10


HOP_DY_MAX = 20
HOP_CUM_SLACK = 4
XCHK_GAP = 4
FLAT_EPS = 0.005
D1_FULL = 240


def _fill_gaps(adv, ncc, ncc_min=NCC_MIN):
    n = len(adv)
    good = (ncc >= ncc_min) & np.isfinite(adv)
    gap = ~good
    out = adv.copy()
    if gap.any():
        if good.sum() < 2:
            raise SystemExit('可信帧不足 2，无法插值')
        idx = np.arange(n)
        out[gap] = np.interp(idx[gap], idx[good], adv[good])
    return out, gap


def _window_votes(adv_filled):
    clipped = np.clip(adv_filled, -CLIP, CLIP)
    sums = np.convolve(clipped, np.ones(W), mode='valid')
    low = sums < TAU * W
    n = len(adv_filled)
    diff = np.zeros(n + 1, dtype=int)
    for i in np.flatnonzero(low):
        diff[i] += 1
        diff[i + W] -= 1
    votes = np.cumsum(diff)[:-1]
    return votes


def _mask_to_runs(mask, min_frames, max_gap):
    runs = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(s, e) for s, e in merged if e - s + 1 >= min_frames]


def _refine_bounds(adv, s, e):
    while s + 1 <= e and adv[s] > TRIM_ADV and adv[s + 1] <= TRIM_NEXT:
        s += 1
    while e + 1 < len(adv) and adv[e] <= TAIL_WEAK and adv[e + 1] <= TAIL_WEAK:
        e += 1
    return s, e


def detect(adv, ncc):
    """帧级驻留检测（已验证判据）。返回 (ranges, adv_filled, gap)。
    refine_bounds 的尾吸收可向后走出多帧，使相邻区间重叠（design s12 实测
    [12,148]∩[113,148]）——此处排序后合并重叠区间，保证区间互斥。"""
    adv_filled, gap = _fill_gaps(adv, ncc)
    votes = _window_votes(adv_filled)
    runs = _mask_to_runs(votes >= MIN_VOTES, MIN_FRAMES, MAX_GAP)
    ranges = [_refine_bounds(adv_filled, s, e) for s, e in runs]
    ranges.sort()
    merged = []
    for s, e in ranges:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged], adv_filled, gap


def _station_anchors(kf, off, s, e):
    """检测区间 → 关键帧站：站门通过返回锚点位置列表，否则 (None, info)。"""
    idx = [i for i, k in enumerate(kf) if s <= k <= e]
    info = dict(range=[int(s), int(e)], kf_in_range=len(idx),
                extend_left=False)
    if len(idx) >= 1 and kf[idx[0]] - s >= EXT_LEFT_GAP and idx[0] > 0 \
            and s - kf[idx[0] - 1] <= EXT_LEFT_MAX:
        idx = [idx[0] - 1] + idx
        info['extend_left'] = True
    interior = [50 - off[i][0] for i in idx[1:]]
    info['interior_seams'] = len(interior)
    if len(interior) < MIN_SEAMS:
        info['reject'] = '内部缝<%d' % MIN_SEAMS
        return None, info
    med = float(np.median(interior))
    mean = float(np.mean(interior))
    info['median_new'] = med
    info['mean_new'] = round(mean, 2)
    if med > MED_NEW or mean > MEAN_NEW:
        info['reject'] = '内部缝不够密（中位%.1f 均值%.1f）' % (med, mean)
        return None, info
    return idx, info


def _closure_scan(pa, pb, dy_max):
    """逐 dy 行剖面相关（sm._closure 同式，返回全表供平顶消歧）。"""
    out = []
    for dy in range(0, dy_max + 1):
        a, b = pa[dy:], pb[:50 - dy]
        if len(a) < 30:
            break
        ac, bc = a - a.mean(), b - b.mean()
        den = float(np.sqrt((ac * ac).sum() * (bc * bc).sum()))
        out.append((dy, float((ac * bc).sum() / den) if den > 0 else -1.0))
    return out


def _best_roll_full(A, mA, B, mB, dy):
    """合成缝 d1 全圆种子（sm._roll_ncc 为循环滚转，±240 即覆盖全周向）。"""
    best = (0, -1.0)
    for d1 in range(-D1_FULL, D1_FULL + 1):
        r = sm._roll_ncc(A, mA, B, mB, dy, d1)
        if r > best[1]:
            best = (d1, r)
    return best


def _hop_align(A, mA, B, mB, cum):
    """单跳对齐（强化①②）：窗随累计收紧＋平顶消歧＋交叉核对。
    返回 (dy, corr, d1)；跳不成立返回 None。"""
    pa, pb = sm._vprof(A, mA), sm._vprof(B, mB)
    dy_max = int(min(HOP_DY_MAX, max(0.0, cum) + HOP_CUM_SLACK))
    tab = _closure_scan(pa, pb, dy_max)
    if not tab:
        return None
    peak = max(r for _d, r in tab)
    if peak < sm.CORR_MIN:
        return None
    near = [d for d, r in tab if r >= peak - FLAT_EPS]
    dy = min(near, key=lambda d: abs(d - cum))
    if abs(dy - cum) > XCHK_GAP:
        return None
    d1, _ncc = _best_roll_full(A, mA, B, mB, dy)
    return dy, peak, int(d1)


def _fold_chain(pos, kf, strips, masks, adv_filled, ctrl):
    """逐跳链折。pos＝站内可信锚点的 kf 位置序（升序）。
    每跳向最远可闭合后继直连（优先缝门通过者），无候选则如实保留下一锚点。
    返回 (seams, kept, dropped, log)：seams＝[(pi, pj, dy, d1, gate, corr,
    cum)]（pi/pj 为 kf 位置）；kept＝如实保留的锚点位置；dropped＝移除带位置。"""

    def cum_of(fa, fb):
        return float(np.sum(np.clip(adv_filled[fa + 1:fb + 1], -CLIP, CLIP)))

    seams, kept, dropped, log = [], set(), set(), []
    i, n = 0, len(pos)
    while i < n - 1:
        fa = kf[pos[i]]
        pick, far = None, None
        for t in range(n - 1, i, -1):
            fb = kf[pos[t]]
            cum = cum_of(fa, fb)
            r = _hop_align(strips[fa], masks[fa], strips[fb], masks[fb], cum)
            if r is None:
                continue
            dy, corr, d1 = r
            if far is None:
                far = (t, dy, corr, d1, cum)
            if sm._gate_at(strips[fa], masks[fa], strips[fb], masks[fb],
                           50 - dy, ctrl, d1):
                pick = (t, dy, corr, d1, cum, True)
                break
        if pick is None and far is not None:
            t, dy, corr, d1, cum = far
            pick = (t, dy, corr, d1, cum, False)
        if pick is None:
            kept.add(pos[i + 1])
            log.append(dict(hop=[int(fa), int(kf[pos[i + 1]])], ok=False,
                            note='无可闭合后继，如实保留'))
            i += 1
            continue
        t, dy, corr, d1, cum, gate = pick
        seams.append((pos[i], pos[t], int(dy), int(d1), bool(gate),
                      float(corr), cum))
        log.append(dict(hop=[int(fa), int(kf[pos[t]])], ok=True, dy=int(dy),
                        corr=round(float(corr), 3), d1=int(d1),
                        cum=round(cum, 1), gate=bool(gate),
                        dropped=t - i - 1))
        dropped |= set(range(pos[i] + 1, pos[t]))
        i = t
    return seams, kept, dropped, log


def fold(prep, verbose=True):
    """x26 驻留站折叠；返回新 prep（原 dict 不改），日志在 ['dwell']。"""
    kf = [int(x) for x in prep['kf_idx']]
    off = [tuple(o) for o in prep['kf_off']]
    sp = list(prep['seam_pass']) if prep['seam_pass'] is not None else None
    strips, masks = prep['strips'], prep['masks']
    ctrl = prep['control'] if prep['control'] else 0.563
    adv, ncc = measure_advance(strips, masks)
    ranges, adv_filled, _gap = detect(adv, ncc)
    bad = set(prep.get('center_guard', {}).get('frames', []))
    stations, drop, synth = [], set(), {}
    for s, e in ranges:
        a = np.clip(adv_filled[s:e + 1], -CLIP, CLIP)
        auc = float(np.abs(a).sum())
        eff = abs(float(a.sum())) / auc if auc > 0 else 0.0
        idx, info = _station_anchors(kf, off, s, e)
        if idx is None:
            stations.append(dict(frames=[int(s), int(e)],
                                 reject=info.get('reject'),
                                 interior=info.get('interior_seams'),
                                 monotony=round(eff, 2)))
            continue
        if eff > E_MAX:
            stations.append(dict(frames=[int(s), int(e)],
                                 reject='单调爬行（E=%.2f＞%.2f，净推进为'
                                        '真实深度，拒折）' % (eff, E_MAX),
                                 interior=info['interior_seams'],
                                 monotony=round(eff, 2)))
            continue
        pos = [p for p in idx if kf[p] not in bad]
        if len(pos) < 2:
            stations.append(dict(frames=[int(s), int(e)],
                                 reject='可信锚点不足',
                                 monotony=round(eff, 2)))
            continue
        seams, kept, dropped, flog = _fold_chain(pos, kf, strips, masks,
                                                 adv_filled, ctrl)
        booked = sum(50 - off[p][0] for p in range(pos[0] + 1, pos[-1] + 1))
        residual = sum(x[2] for x in seams) + sum(50 - off[p][0]
                                                  for p in kept)
        stations.append(dict(frames=[int(s), int(e)],
                             monotony=round(eff, 2),
                             interior=info['interior_seams'],
                             median_new=info.get('median_new'),
                             mean_new=info.get('mean_new'),
                             extend_left=info.get('extend_left', False),
                             anchors=len(pos), hops=len(seams),
                             kept=len(kept), dropped=len(dropped),
                             booked_rows=int(booked),
                             residual_rows=int(residual),
                             recovered=int(booked - residual),
                             log=flog))
        if not dropped:
            continue
        drop |= dropped
        for (pi, pj, dy, d1, gate, _corr, _cum) in seams:
            synth[pj] = (dy, d1, gate)
    if not drop:
        if verbose:
            print('dwell_fold: %d 个候选区间、0 站折叠（%s）' % (
                len(ranges), '无候选' if not ranges else '站门/闭合拒收'))
        out = dict(prep)
        out['dwell'] = stations
        return out
    new_kf, new_off, new_sp = [kf[0]], [list(off[0])], []
    for p in range(1, len(kf)):
        if p in drop:
            continue
        new_kf.append(kf[p])
        if p in synth:
            dy, d1, gate = synth[p]
            new_off.append([50 - int(dy), int(d1)])
            new_sp.append(bool(gate))
        else:
            new_off.append(list(off[p]))
            new_sp.append(bool(sp[p - 1]) if sp is not None else None)
    out = dict(prep)
    out['kf_idx'] = [int(x) for x in new_kf]
    out['kf_off'] = [[int(a), int(b)] for a, b in new_off]
    out['seam_pass'] = new_sp if sp is not None else None
    out['dwell'] = stations
    if verbose:
        rec = sum(st.get('recovered', 0) for st in stations)
        nst = sum(1 for st in stations if st.get('dropped'))
        print('dwell_fold: 检测 %d 区间、折叠 %d 站、移除 %d 冗余带'
              '（链上虚增约 %d 行回收）' % (len(ranges), nst, len(drop), rec))
    return out


def prep_x26(prep_raw, verbose=True):
    """Apply sequential station closure followed by the short-run station merge."""
    p = fold(prep_raw, verbose=verbose)
    return sm.merge(p, verbose=verbose)

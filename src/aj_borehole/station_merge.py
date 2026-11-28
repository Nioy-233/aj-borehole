"""Remove redundant pairwise keyframes during stationary intervals."""
import numpy as np

STATION_NEW = 2
MIN_RUN = 5
MAX_DY = 8
CORR_MIN = 0.6
_W = (0.114, 0.587, 0.299)


def _vprof(S, m):
    g = S.astype(np.float32)
    g = g[..., 0] * _W[0] + g[..., 1] * _W[1] + g[..., 2] * _W[2]
    w = (m > 0.5).astype(np.float32)
    return (g * w).sum(1) / np.maximum(w.sum(1), 1.0)


def _closure(A, mA, B, mB, dy_max=MAX_DY):
    """站首→站尾直接对齐：返回 (dy*, corr*)，dy*＝B 相对 A 的净新增行数。
    dy_max＝搜索上限：x23 站内净推进≈0 用缺省 8；x25 跨带直连的预期推进
    可达几十行，调用方按组内新增行数传入。"""
    pa, pb = _vprof(A, mA), _vprof(B, mB)
    best = (-1, -1.0)
    for dy in range(0, dy_max + 1):
        a, b = pa[dy:], pb[:50 - dy]
        if len(a) < 30:
            break
        ac, bc = a - a.mean(), b - b.mean()
        den = float(np.sqrt((ac * ac).sum() * (bc * bc).sum()))
        r = float((ac * bc).sum() / den) if den > 0 else -1.0
        if r > best[1]:
            best = (dy, r)
    return best


def _roll_ncc(A, mA, B, mB, dy, d1):
    """fuse/seam_score 同符约定：B 先 roll(-d1)，与 A 在 dy* 重叠区比灰度 NCC。"""
    a = A[dy:].astype(np.float32)
    b = B[:50 - dy].astype(np.float32)
    ma = mA[dy:] > 0.5
    mb = mB[:50 - dy] > 0.5
    b = np.roll(b, -int(d1), axis=1)
    mb = np.roll(mb, -int(d1), axis=1)
    m = ma & mb
    if m.sum() < 3000:
        return -1.0
    ga = a[..., 0] * _W[0] + a[..., 1] * _W[1] + a[..., 2] * _W[2]
    gb = b[..., 0] * _W[0] + b[..., 1] * _W[1] + b[..., 2] * _W[2]
    av, bv = ga[m], gb[m]
    ac, bc = av - av.mean(), bv - bv.mean()
    den = float(np.sqrt((ac * ac).sum() * (bc * bc).sum()))
    return float((ac * bc).sum() / den) if den > 0 else -1.0


def _best_roll(A, mA, B, mB, dy, rng=60):
    """合成缝 d1 种子：扫描周向滚转（fuse 同约定），返回 (d1*, ncc)。"""
    best = (0, -1.0)
    for d1 in range(-rng, rng + 1):
        r = _roll_ncc(A, mA, B, mB, dy, d1)
        if r > best[1]:
            best = (d1, r)
    return best


def _gate_at(A, mA, B, mB, d0, ctrl, d1=0):
    """合成缝标准缝门（与 _p2_common._gate_fn 同式）；d1≠0 时先按 fuse
    同约定滚转 B 再验（门本身无周向参数，滚动漂移大的站必须滚后复验）。"""
    from .seam_gate import DEPTH_BANDS, band_ncc_at
    if int(d1):
        B = np.roll(B, -int(d1), axis=1)
        mB = np.roll(mB, -int(d1), axis=1)
    shift = A.shape[0] - d0
    bands = list(DEPTH_BANDS)
    if d0 < 18:
        bands = [(1, 6), (7, 6), (max(1, d0 - 8), 6)]
    ns = []
    for y0, hh in bands:
        t0 = y0 + int(round(shift))
        if t0 < 0 or t0 + hh > B.shape[0] or y0 + hh > d0:
            continue
        ns.append(band_ncc_at(A, mA, B, mB, y0, hh, t0))
    ns = [n for n in ns if n > -1]
    return bool(ns) and float(np.median(ns)) >= ctrl + 0.03


def _fold(kf, strips, masks, a, b, ctrl, depth=0, dy_max=MAX_DY):
    """站内 [a,b]（带序号，含端点）递归折叠：直连缝门过即收口；不过且可细分
    则对半（端点光照/滚转漂移随跨度减小），直到过门或短到只能如实硬切。
    返回 (ok, seams, dropped)：ok=False＝闭合不成立（调用方整站保留，
    防误伤）；seams/dropped 仅在成功分支有效（事务性，半途失败不外泄）。"""
    dy, corr = _closure(strips[kf[a]], masks[kf[a]],
                        strips[kf[b]], masks[kf[b]], dy_max)
    if dy < 0 or corr < CORR_MIN:
        return False, [], set()
    d1, _nccr = _best_roll(strips[kf[a]], masks[kf[a]],
                           strips[kf[b]], masks[kf[b]], dy)
    gate = _gate_at(strips[kf[a]], masks[kf[a]], strips[kf[b]], masks[kf[b]],
                    50 - dy, ctrl, d1)
    if gate or b - a < 2 or depth >= 6:
        return True, [(a, b, int(dy), int(d1), bool(gate))], \
            set(range(a + 1, b))
    mid = (a + b) // 2
    ok1, s1, d1set = _fold(kf, strips, masks, a, mid, ctrl, depth + 1, dy_max)
    ok2, s2, d2set = _fold(kf, strips, masks, mid, b, ctrl, depth + 1, dy_max)
    if not (ok1 and ok2):
        return False, [], set()
    return True, s1 + s2, d1set | d2set


def merge(prep, verbose=True):
    """Merge stations in the pairwise reference when closure reproduces the observed overlap."""
    kf = list(prep['kf_idx'])
    off = [list(o) for o in prep['kf_off']]
    sp = list(prep['seam_pass']) if prep['seam_pass'] is not None else None
    strips, masks = prep['strips'], prep['masks']
    ctrl = prep['control'] if prep['control'] else 0.563
    N = len(kf)

    runs, s = [], 1
    while s < N:
        if 50 - off[s][0] <= STATION_NEW:
            e = s
            while e + 1 < N and 50 - off[e + 1][0] <= STATION_NEW:
                e += 1
            if e - s + 1 >= MIN_RUN:
                runs.append((s, e))
            s = e + 1
        else:
            s += 1

    stations, drop, synth = [], set(), {}
    for a, b in runs:
        ok, seams_out, dropped_run = _fold(kf, strips, masks, a, b, ctrl)
        if not ok:
            stations.append(dict(frames=[int(kf[a]), int(kf[b])],
                                 seams=[a, b], dropped=0, dy=None,
                                 corr=None, gate=None,
                                 note='闭合不成立，整站保留（防误伤）'))
            continue
        drop |= dropped_run
        for (i, j, dy, d1, gate) in seams_out:
            synth[j] = (i, dy, d1, gate)
        ncut = sum(1 for g in (x[4] for x in seams_out) if not g)
        stations.append(dict(frames=[int(kf[a]), int(kf[b])],
                             seams=[a, b], dropped=len(dropped_run),
                             dy=int(seams_out[0][2]), d1=int(seams_out[0][3]),
                             corr=None, gate=ncut == 0,
                             cuts=ncut, folded=len(seams_out),
                             note='驻留站折叠：%d 条合成缝（硬切 %d），'
                                  'd0/d1 首＝%d/%+d'
                                  % (len(seams_out), ncut,
                                     50 - seams_out[0][2], seams_out[0][3])))
    if not drop:
        if verbose and stations:
            print('station_merge: %d 个游程均闭合不成立，未归并' % len(stations))
        out = dict(prep)
        out['stations'] = stations
        return out

    new_kf, new_off, new_sp = [kf[0]], [off[0]], []
    for idx in range(1, N):
        if idx in drop:
            continue
        new_kf.append(kf[idx])
        if idx in synth:
            i, dy, d1, gate = synth[idx]
            new_off.append([50 - int(dy), int(d1)])
            new_sp.append(bool(gate))
        else:
            new_off.append(off[idx])
            new_sp.append(bool(sp[idx - 1]) if sp is not None else None)
    out = dict(prep)
    out['kf_idx'] = [int(x) for x in new_kf]
    out['kf_off'] = [[int(a), int(b)] for a, b in new_off]
    out['seam_pass'] = new_sp if sp is not None else None
    out['stations'] = stations
    if verbose:
        nrow = sum(50 - off[k][0] for k in drop)
        print('station_merge: 折叠 %d 站、移除 %d 冗余带（链上虚增约 %d 行回收）'
              % (sum(1 for st in stations if st['dropped']), len(drop), nrow))
    return out

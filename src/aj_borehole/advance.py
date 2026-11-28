"""Masked multiframe advancement measurements and robust coordinate fitting."""
import time

import cv2
import numpy as np

H = 50
L = 20
NCC_MIN = 0.70            # 观测准入：NCC 下限（技术规格 §2）
CONS_MIN = 2.0 / 3.0      # 观测准入：3 带中至少 2 带一致
PSR_MIN = 1.20            # 观测准入：峰对比度下限（弱纹理平坦曲线的杀手）
NCC_L1_MIN = 0.70         # lag=1 骨架测量门（与 x19 measure_advance 的 min_ncc 同值）
CONS_L1_MIN = 0.50        # lag=1 带间一致率下限（4 带里 2 带）
PSR_L1_MIN = 1.00         # lag=1 PSR 下限（206 类弱证据段需要它压住整数化偏置）
A_MIN, A_MAX = -2, 42     # 单次可测推进范围（ov = 50-a ∈ [8,52]；-2 让 a≈0 的峰不触边）
WIN_LO, WIN_HI = 3.0, 38.0   # 远距对可测窗口（预判推进，行）
HUBER_DELTA = 1.0         # 行
IRLS_ITERS = 15
MIN_PX = 500              # 单次 NCC 的最少有效像素
AMBIG_PENALTY = 0.5       # 多峰近平观测的权重折减
LAG_DECAY = 0.30          # 权重按 lag 衰减：w /= (1 + 0.30*(lag-1))（lag=20 仅 0.15）
RIDGE = 1e-9              # 正规方程对角抖动
SOFT_W = 1e-3             # 无观测帧软锚（保持方程非奇异 + 给插值）

def prepare(strips, masks, upto=None):
    """float32 灰度 + 掩码 + 预乘（A=gi*mi, A2），避免逐候选重复乘法。"""
    n = len(strips) if upto is None else upto
    g, mf, A, A2 = [], [], [], []
    for k in range(n):
        gi = np.asarray(strips[k], np.float32).mean(axis=2)
        mi = (np.asarray(masks[k], np.float32) > 0.5).astype(np.float32)
        ai = gi * mi
        g.append(gi)
        mf.append(mi)
        A.append(ai)
        A2.append(ai * ai)
    return g, mf, A, A2


def _band_curve(Ai, A2i, mi, Aj, A2j, mj, y0, h, s_lo, s_hi):
    """Masked NCC at each candidate shift using six sliding sufficient sums."""
    lo, hi = max(0, s_lo), min(s_hi, H - h - y0)
    ss = np.arange(lo, hi + 1, dtype=np.int32)
    if not ss.size:
        return ss, np.empty(0, np.float64)
    fixed = slice(y0, y0 + h)
    search = slice(y0 + lo, y0 + hi + h)

    def dot(template, image):
        return cv2.matchTemplate(image[search], template[fixed], cv2.TM_CCORR).ravel().astype(np.float64)

    n = np.rint(dot(mi, mj))
    nsafe = np.maximum(n, 1)
    sa, sb = dot(Ai, mj), dot(mi, Aj)
    va = dot(A2i, mj) - sa * sa / nsafe
    vb = dot(mi, A2j) - sb * sb / nsafe
    selected = (n >= MIN_PX) & (va > n * 1e-3) & (vb > n * 1e-3)
    vals = np.full(len(ss), np.nan)
    vals[selected] = np.clip((dot(Ai, Aj)[selected] - sa[selected] * sb[selected] / n[selected])
                            / np.sqrt(va[selected] * vb[selected]), -1, 1)
    return ss, vals


def _peak(ss, vals):
    """曲线峰：整数 argmax + 抛物线亚像素 + PSR + 是否触边。"""
    if vals.size == 0 or not np.isfinite(vals).any():
        return None
    k = int(np.where(np.isfinite(vals), vals, -9.0).argmax())
    peak = float(vals[k])
    frac = 0.0
    if 0 < k < vals.size - 1 and np.isfinite(vals[k - 1]) and np.isfinite(vals[k + 1]):
        den = float(vals[k - 1]) - 2.0 * peak + float(vals[k + 1])
        if abs(den) > 1e-9:
            frac = float(np.clip(0.5 * (float(vals[k - 1]) - float(vals[k + 1])) / den,
                                 -0.5, 0.5))
    vv = vals[np.isfinite(vals)]
    mu, sd = float(vv.mean()), float(vv.std())
    psr = (peak - mu) / sd if sd > 1e-9 else 0.0
    edge = (k <= 0) or (k >= vals.size - 1)
    return dict(s=float(ss[k]) + frac, s_int=int(ss[k]), ncc=peak,
                psr=float(psr), edge=bool(edge))


def _bands_for_adv(a_pred, h=8):
    """按预判推进选可测行带：只用 A 中能落进 B 的行（y0 + a + h <= H）。"""
    usable = H - int(round(a_pred))
    if usable < h + 4:
        return []
    max_start = usable - h - 2
    starts = sorted(set(int(round(x)) for x in (2, max_start / 2.0, max_start)))
    return [(s, h) for s in starts if 0 <= s <= max_start]


def measure_pair(Ai, A2i, mi, Aj, A2j, mj, a_pred=None, win=8,
                 full_scan=False):
    """4 行带位移测量（与 x19 measure_advance 同族：带中位数）。

    a = 推进行数（新内容行数）= 带内最佳行移的带中位数；cons = 带间一致率；
    ncc = 带 ncc 中位数；psr = 带 PSR 中位数。
    a_pred 给定⇒按预判选可测带并只在 [a_pred-win, a_pred+win] 内扫描
    （远距对必须这样扫：否则累计推进超出单次可测上限会把峰压到 a≈0）。
    """
    if a_pred is None or full_scan:
        bands = [(4, 10), (14, 10), (24, 10), (34, 10)]
        s_lo, s_hi = A_MIN, A_MAX
    else:
        bands = _bands_for_adv(a_pred)
        s_lo = max(A_MIN, int(round(a_pred)) - win)   # A_MIN=-2 允许"零推进"
        s_hi = min(A_MAX, int(round(a_pred)) + win)
    if not bands:
        return None
    per = []
    for (y0, h) in bands:
        ss, vals = _band_curve(Ai, A2i, mi, Aj, A2j, mj, y0, h, s_lo, s_hi)
        pk = _peak(ss, vals)
        if pk is None or not np.isfinite(pk['ncc']):
            continue
        per.append(pk)
    if not per:
        return None
    shifts = np.maximum(np.asarray([p['s'] for p in per], np.float64), 0.0)
    a = float(np.median(shifts))       # 物理上推进非负：负移量即"零推进"
    cons = float(np.mean(np.abs(shifts - a) <= 1.0))
    nccs = np.asarray([p['ncc'] for p in per], np.float64)
    psrs = np.asarray([p['psr'] for p in per], np.float64)
    # 触边只看"上边界/下边界"：峰卡在扫描端点说明真峰在窗外
    edge = (a >= A_MAX - 0.5) or (a <= A_MIN + 0.5)
    return dict(a=round(a, 3), ncc=round(float(np.median(nccs)), 4),
                cons=round(cons, 3), psr=round(float(np.median(psrs)), 3),
                n_band=len(per), n_alt=sum(1 for p in per if p['psr'] < PSR_MIN),
                edge=bool(edge), ov=int(H - int(round(a))),
                a_int=int(round(a)))


def measure_multi_lag(A, A2, mf, L=L, verbose=True, tag='', t_chain=None):
    """0 < j-i <= L 的全部帧对。

    lag=1 用全扫描（无预判，t_chain 未知）；lag>=2 用 t_chain 预判选带 + 窗口扫描。
    t_chain 先由 lag=1 粗链估计（这里内部先算 lag=1 一遍）。
    """
    T = len(A)
    cols = {k: [] for k in ('i', 'j', 'a', 'ncc', 'cons', 'psr', 'n_alt',
                            'edge', 'a_int', 'n_band')}
    n_meas = n_none = 0
    t0 = time.time()
    # 第一遍：lag=1 全扫描
    lag1 = {}
    for i in range(T - 1):
        r = measure_pair(A[i], A2[i], mf[i], A[i + 1], A2[i + 1], mf[i + 1],
                         a_pred=None, full_scan=True)
        if r is not None:
            lag1[i] = r
            n_meas += 1
        else:
            n_none += 1
    # 粗链（供 lag>=2 预判）
    step = np.full(max(T - 1, 1), np.nan)
    for i, r in lag1.items():
        step[i] = r['a']
    med = float(np.nanmedian(step)) if np.isfinite(step).any() else 0.0
    step_f = np.where(np.isfinite(step), step, med)
    tc = np.concatenate([[0.0], np.cumsum(step_f[:T - 1])])
    for i in range(T):
        if i in lag1:
            r = lag1[i]
            cols['i'].append(i); cols['j'].append(i + 1); cols['a'].append(r['a'])
            cols['ncc'].append(r['ncc']); cols['cons'].append(r['cons'])
            cols['psr'].append(r['psr']); cols['n_alt'].append(r['n_alt'])
            cols['edge'].append(r['edge']); cols['a_int'].append(r['a_int'])
            cols['n_band'].append(r['n_band'])
        for j in range(i + 2, min(i + L, T - 1) + 1):
            pred = float(tc[j] - tc[i])
            if not 1.0 <= pred <= A_MAX:
                continue
            r = measure_pair(A[i], A2[i], mf[i], A[j], A2[j], mf[j],
                             a_pred=pred, win=8)
            if r is None:
                n_none += 1
                continue
            n_meas += 1
            cols['i'].append(i); cols['j'].append(j); cols['a'].append(r['a'])
            cols['ncc'].append(r['ncc']); cols['cons'].append(r['cons'])
            cols['psr'].append(r['psr']); cols['n_alt'].append(r['n_alt'])
            cols['edge'].append(r['edge']); cols['a_int'].append(r['a_int'])
            cols['n_band'].append(r['n_band'])
        if verbose and (i % 100 == 0):
            print('   [%s] i=%d/%d pairs=%d %.0fs'
                  % (tag, i, T, n_meas, time.time() - t0), flush=True)
    out = dict(i=np.asarray(cols['i'], np.int32),
               j=np.asarray(cols['j'], np.int32),
               a=np.asarray(cols['a'], np.float64),
               ncc=np.asarray(cols['ncc'], np.float64),
               cons=np.asarray(cols['cons'], np.float64),
               psr=np.asarray(cols['psr'], np.float64),
               n_alt=np.asarray(cols['n_alt'], np.int32),
               edge=np.asarray(cols['edge'], bool),
               a_int=np.asarray(cols['a_int'], np.int32),
               n_band=np.asarray(cols['n_band'], np.int32),
               t_chain_raw=tc,
               stats=dict(n_pairs=n_meas, fail_none=n_none,
                          elapsed_sec=round(time.time() - t0, 1)))
    return out


# ============================================================ 相邻累加 baseline
def chain_baseline(raw, T):
    """lag=1 且过质量门的观测做累加（＝现链做法）；缺测按中位步长补齐。"""
    m = (raw['j'] - raw['i'] == 1)
    # 三重门（cons/PSR 必须保留：只按 ncc 门会让"峰在远处、曲线平"的伪测量
    # 混进累加线，206 的 chain=1844 vs 实测 1268 就是这么来的）；
    # 缺测由下面的 np.interp 补，不再用中位步长（s10 的 chain=183 是补洞方式错，不是门错）。
    ok = m & (raw['ncc'] >= NCC_MIN) & (raw['cons'] >= CONS_MIN) \
        & (raw['psr'] >= PSR_MIN)
    step = np.full(max(T - 1, 1), np.nan)
    for e in np.where(ok)[0]:
        step[raw['i'][e]] = raw['a'][e]
    med = float(np.nanmedian(step)) if np.isfinite(step).any() else 0.0
    n_missing = int((~np.isfinite(step)).sum())
    # 缺测**线性插值**（与 x19 measure_advance 的 np.interp 同做法）；
    # 用"中位数补洞"会把无观测段整段压成 0（s10 的 chain=183 vs x19 725 就是这个 bug）。
    xx = np.arange(step.size)
    good = np.isfinite(step)
    if good.sum() >= 2:
        step = np.interp(xx, xx[good], step[good])
    else:
        step = np.full(step.size, med)
    t = np.concatenate([[0.0], np.cumsum(step[:T - 1])])
    return t, dict(n_lag1=int(m.sum()), n_lag1_ok=int(ok.sum()),
                   n_missing=n_missing, med_step=round(med, 3))


# ============================================================ 观测准入
def gate_obs(raw, pred, use_window=True):
    """三重质量门 + 远距对可测窗口（lag=1 不受窗口限制）。返回 mask 与统计。"""
    lag = raw['j'] - raw['i']
    l1 = lag == 1
    # lag=1 是"骨架测量"（与 x19 同口径、已标定一致），门槛放宽以免断图；
    # lag>=2 远距对证据弱，仍用三重门。
    m_ncc = np.where(l1, raw['ncc'] >= NCC_L1_MIN, raw['ncc'] >= NCC_MIN)
    m_cons = np.where(l1, raw['cons'] >= CONS_L1_MIN, raw['cons'] >= CONS_MIN)
    m_psr = np.where(l1, raw['psr'] >= PSR_L1_MIN, raw['psr'] >= PSR_MIN)
    m_edge = ~(raw['edge'] & (raw['a_int'] >= A_MAX))
    base = m_ncc & m_cons & m_psr & m_edge
    pred_adv = pred[raw['j']] - pred[raw['i']]
    if use_window:
        m_win = ((lag == 1) & base) | ((lag > 1) & (pred_adv >= WIN_LO)
                                       & (pred_adv <= WIN_HI) & base)
    else:
        m_win = base
    drops = dict(drop_ncc=int((~m_ncc).sum()),
                 drop_cons=int((m_ncc & ~m_cons).sum()),
                 drop_psr=int((m_ncc & m_cons & ~m_psr).sum()),
                 drop_edge=int((m_ncc & m_cons & m_psr & ~m_edge).sum()),
                 drop_window=int((base & ~m_win).sum()))
    # 逐 lag 的丢弃统计（定位坏 lag 段）
    by_lag = {}
    for k in range(1, L + 1):
        mm = lag == k
        if not mm.any():
            continue
        by_lag[int(k)] = dict(n=int(mm.sum()), kept=int((m_win & mm).sum()))
    w = (raw['ncc'] ** 2) * raw['cons'] * np.minimum(1.0, raw['psr'] / 3.0)
    w = np.where(raw['n_alt'] > 0, w * AMBIG_PENALTY, w)
    # lag 衰减：远距对的可测带只能落在条带上部，与 lag=1 的 4 带约定不完全同源，
    # 存在约 10% 的约定偏差；按 lag 衰减权重，让已标定的 lag=1 骨架主导标尺。
    w = w / (1.0 + LAG_DECAY * np.maximum(lag - 1, 0))
    return m_win, w, drops, by_lag

def _banded_normal_eq(T, ii, jj, a, w, anchor_idx=None, anchor_val=None,
                      anchor_w=0.0):
    """构造带状正规方程 H t = b，t_0=0 规范固定；D[p+d, i] = H[i, i+d]。"""
    p = L
    D = np.zeros((2 * p + 1, T), np.float64)
    b = np.zeros(T, np.float64)
    dd = jj - ii
    np.add.at(D[p], ii, w)
    np.add.at(D[p], jj, w)
    for off in np.unique(dd):
        m = dd == off
        np.add.at(D[p + off], ii[m], -w[m])      # H[i, j]
        np.add.at(D[p - off], jj[m], -w[m])      # H[j, i]
    np.add.at(b, jj, w * a)
    np.add.at(b, ii, -w * a)
    if anchor_idx is not None and anchor_idx.size:
        D[p, anchor_idx] += anchor_w
        b[anchor_idx] += anchor_w * anchor_val
    D[:, 0] = 0.0
    D[p, 0] = 1.0
    b[0] = 0.0
    for i in range(1, min(p, T - 1) + 1):
        D[p - i, i] = 0.0
    return D, b, p


def banded_solve(D, b, p):
    """无主元带状 LU（对角占优 SPD），就地分解 + 前代/回代。"""
    T = b.size
    for k in range(T):
        piv = D[p, k]
        if abs(piv) < RIDGE:
            piv = RIDGE if piv >= 0 else -RIDGE
            D[p, k] = piv
        kmax = min(p, T - 1 - k)
        if kmax <= 0:
            continue
        for d in range(1, kmax + 1):
            l = D[p - d, k + d] / piv
            if l == 0.0:
                continue
            D[p - d, k + d] = l
            # H[i,j] -= l*H[k,j]：行 i=k+d 的槽 m-d（m=1..p）减 l*H[k,k+m]
            tgt = D[p + 1 - d:2 * p + 1 - d, k + d]
            tgt -= l * D[p + 1:2 * p + 1, k]
    y = b.copy()
    for k in range(T):
        kmax = min(p, T - 1 - k)
        for d in range(1, kmax + 1):
            y[k + d] -= D[p - d, k + d] * y[k]
    x = y.copy()
    for k in range(T - 1, -1, -1):
        kmax = min(p, T - 1 - k)
        if kmax > 0:
            for d in range(1, kmax + 1):
                x[k] -= D[p + d, k] * x[k + d]
        x[k] /= D[p, k]
    return x



def isotonic_nondec(t, w=None):
    """PAV 保序回归：把 t 投影成非减序列，最小化 Σ w_i (t_i - t_i^IRLS)²。

    DP 选帧要求 t 单调（物理上孔深不可逆）；IRLS 的局部可辨识性差时会出现
    小幅后退（s10/206/design_s05 都报过 DAG 不可达）。PAV 是"在非减锥上做
    L2 投影"的精确解（O(T)，栈实现），不引入新参数。
    """
    T = t.size
    if T <= 1:
        return t.copy()
    val = np.asarray(t, np.float64).copy()
    wt = np.ones(T) if w is None else np.asarray(w, np.float64).copy()
    wt = np.maximum(wt, 1e-6)
    stack_v, stack_w, stack_n = [], [], []
    for k in range(T):
        v, ww, n = float(val[k]), float(wt[k]), 1
        while stack_v and stack_v[-1] > v:
            pv, pw, pn = stack_v.pop(), stack_w.pop(), stack_n.pop()
            v = (pv * pw + v * ww) / (pw + ww)
            ww = pw + ww
            n = pn + n
        stack_v.append(v)
        stack_w.append(ww)
        stack_n.append(n)
    out = np.empty(T, np.float64)
    pos = 0
    for v, n in zip(stack_v, stack_n):
        out[pos:pos + n] = v
        pos += n
    return out


def measure_observations(strips, masks):
    """Return reliable multiframe matches and the adjacent-frame observations."""
    n = len(strips)
    if n <= 1:
        empty = np.empty(0)
        return empty.astype(int), empty.astype(int), empty, empty, empty, empty
    _, mf, premult, squared = prepare(strips, masks)
    raw = measure_multi_lag(premult, squared, mf, verbose=False)
    forecast, _ = chain_baseline(raw, n)
    keep, weights, _, _ = gate_obs(raw, forecast)
    adjacent = np.full(n-1, np.nan)
    adjacent_ncc = adjacent.copy()
    direct = raw["j"] - raw["i"] == 1
    idx = raw["i"][direct & keep]
    adjacent[idx] = raw["a"][direct & keep]
    adjacent_ncc[raw["i"][direct]] = raw["ncc"][direct]
    return raw["i"][keep], raw["j"][keep], raw["a"][keep], weights[keep], adjacent, adjacent_ncc


def independently_observed_runs(n, ii, jj):
    """Break at any frame boundary across which no qualified pair was observed."""
    changes = np.zeros(n, dtype=int)
    np.add.at(changes, ii, 1)
    np.add.at(changes, jj, -1)
    starts = [0, *(np.flatnonzero(np.cumsum(changes)[:-1] == 0) + 1), n]
    return zip(starts, starts[1:])


def fit_observed_coordinate(n, ii, jj, advance, weights):
    """Huber fit followed by a weighted nondecreasing projection.

    Sparse boundary-crossing matches identify the fitted run. Very small
    adjacent regularization stabilizes interleaved components inside that run.
    It is never used to connect different observation runs.
    """
    if n <= 1:
        return np.zeros(n, float)
    adjacent = np.arange(n-1)
    exposure = np.bincount(ii, minlength=n) + np.bincount(jj, minlength=n)
    total = np.zeros(n)
    support = np.zeros(n)
    np.add.at(total, ii, advance / (jj - ii))
    np.add.at(total, jj, -advance / (jj - ii))
    np.add.at(support, ii, 1)
    np.add.at(support, jj, -1)
    local_prior = np.cumsum(total)[:-1] / np.maximum(np.cumsum(support)[:-1], 1)
    estimated = np.r_[0., np.cumsum(local_prior)]
    starts, ends = np.r_[ii, adjacent], np.r_[jj, adjacent + 1]
    observed = np.r_[advance, local_prior]
    base_weights = np.r_[weights, np.full(n-1, SOFT_W)]
    for _ in range(IRLS_ITERS):
        error = estimated[ends] - estimated[starts] - observed
        robust = base_weights * np.minimum(1., HUBER_DELTA / np.maximum(np.abs(error), 1.e-9))
        band, rhs, width = _banded_normal_eq(n, starts, ends, observed, robust)
        updated = banded_solve(band, rhs, width)
        if np.max(np.abs(updated-estimated)) < 1.e-5:
            estimated = updated
            break
        estimated = updated
    projected = isotonic_nondec(estimated, np.maximum(exposure, 1))
    return projected - projected[0]


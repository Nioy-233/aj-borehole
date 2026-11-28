"""Select minimum-size keyframe chains with three-strip common row support."""
from dataclasses import dataclass

import numpy as np

from .advance import fit_observed_coordinate, independently_observed_runs, measure_observations
from .seam_gate import DEPTH_BANDS, band_control, band_ncc_at

MIN_OVERLAP = 8
TRIPLE_SUPPORT = 8
MAX_FRAME_SPAN = 400


@dataclass(frozen=True)
class State:
    n_keys: int
    margin: int
    previous: int
    previous_overlap: int


def best_path(t, masks, first, eligible, min_advance=8.0):
    """Choose a minimum-key path to the last reachable endpoint.

    State is the final frame and previous seam overlap. Co-located frames use
    the same spatial station. Only a terminal remainder may be shorter than
    the requested minimum, and it keeps its measured placement.
    """
    n, height = len(t), masks[0].shape[0]
    start = int(first)
    last = n-1
    states = [{} for _ in t]
    anchors = np.rint(t).astype(int)
    visible = np.asarray([m.mean(axis=1) >= .5 for m in masks])
    sentinel = height
    for j in range(start + 1, n):
        if not eligible[j]:
            continue
        lo = max(start, j - MAX_FRAME_SPAN,
                 np.searchsorted(t, t[j] - (height - MIN_OVERLAP) - 1e-9))
        for i in range(j - 1, lo - 1, -1):
            if i != start and not states[i]:
                continue
            advance = anchors[j] - anchors[i]
            if advance < 1:
                continue
            if j != last and advance < min_advance:
                continue
            overlap = height - advance
            if overlap < MIN_OVERLAP:
                continue
            if np.count_nonzero(visible[i, :overlap] & visible[j, advance:]) < MIN_OVERLAP:
                continue
            if i == start:
                candidates = [(sentinel, State(1, sentinel, -1, -1))]
            else:
                candidates = states[i].items()
            for before, state in candidates:
                shared = before + overlap - height
                if state.n_keys != 1 and shared < TRIPLE_SUPPORT:
                    continue
                margin = min(state.margin, shared - TRIPLE_SUPPORT) if state.n_keys != 1 else sentinel
                new = State(state.n_keys + 1, margin, i, before)
                current = states[j].get(overlap)
                if current is None or (new.n_keys, -new.margin) < (current.n_keys, -current.margin):
                    states[j][overlap] = new

    end = next((j for j in range(last, start, -1) if states[j]), start)
    if end == start:
        return [start], []
    overlap = min(states[end], key=lambda d: (states[end][d].n_keys, -states[end][d].margin, -d))
    indices, overlaps = [end], []
    j = end
    while j != start:
        state = states[j][overlap]
        overlaps.append(overlap)
        j, overlap = state.previous, state.previous_overlap
        indices.append(j)
    return indices[::-1], overlaps[::-1]


def _seam_ncc(strips, masks, i, j, overlap):
    shift = strips[i].shape[0] - overlap
    scores = [band_ncc_at(strips[i], masks[i], strips[j], masks[j], start, height, start + shift)
              for start, height in DEPTH_BANDS if start + height <= overlap]
    finite = [float(x) for x in scores if x > -1]
    return float(np.median(finite)) if finite else None


def _triple_rows(masks, frames, before, after):
    """Count geometrically witnessed rows with ≥50% common valid columns."""
    height = masks[0].shape[0]
    first, middle, last = frames
    middle_start = height - before
    last_start = middle_start + height - after
    width = height - last_start
    if width <= 0:
        return 0
    valid = (masks[first][:width]
             & masks[middle][middle_start:middle_start + width]
             & masks[last][last_start:last_start + width])
    return int(np.count_nonzero(valid.mean(axis=1) >= .5))


def _choose_observed_spans(t, masks, min_advance):
    """Yield disjoint covered spans, with standalone observations where needed."""
    n = len(t)
    eligible = np.asarray([mask.mean() >= .5 for mask in masks])
    stations = np.rint(t).astype(int)
    first = 0
    while first < n:
        if not eligible[first] or first == n-1:
            yield [first], [], first, first+1
            first += 1
            continue
        path, overlaps = best_path(t, masks, first, eligible, min_advance)
        stop = int(np.searchsorted(stations, stations[path[-1]], side="right"))
        yield path, overlaps, first, stop
        first = stop


def select_blocks(strips, masks, *, min_advance, margin):
    """Fit a visual trajectory and select disjoint, observed panorama blocks."""
    ii, jj, measurements, weight, adjacent, adjacent_ncc = measure_observations(strips, masks)
    for start, stop in independently_observed_runs(len(strips), ii, jj):
        keep = (ii >= start) & (jj < stop)
        t = fit_observed_coordinate(stop-start, ii[keep]-start, jj[keep]-start,
                                    measurements[keep], weight[keep])
        local_masks = masks[start:stop]
        for path, overlap, start_span, end_span in _choose_observed_spans(
                t, local_masks, min_advance=min(8, min_advance)):
            lo, hi = start_span+start, end_span+start
            sub_strips, sub_masks = strips[lo:hi], masks[lo:hi]
            path = [i+start-lo for i in path]
            span = list(range(lo, hi))
            control = band_control(sub_strips, sub_masks) if len(path) > 2 else 0.
            evidence, passed = [], []
            for k, (i, j, o) in enumerate(zip(path, path[1:], overlap)):
                ncc = _seam_ncc(sub_strips, sub_masks, i, j, o)
                ok = ncc is not None and ncc - control >= margin
                passed.append(ok)
                witness = max(0, overlap[k-1] + o - strips[0].shape[0]) if k else None
                mask_rows = _triple_rows(sub_masks, (path[k-1],i,j), overlap[k-1], o) if k else None
                evidence.append(dict(i=i, j=j, overlap=o, witness_rows=witness,
                                     mask_witness_rows=mask_rows,
                                     ncc=ncc, negative_control=control, passed=ok))
            start_local, stop_local = lo-start, hi-start
            traj = t[start_local:stop_local] - t[start_local]
            selected_pairs = (ii >= lo) & (jj < hi)
            prep = dict(strips=sub_strips, masks=sub_masks, kf_idx=path, kf_off=[(0, 0), *[(d, 0) for d in overlap]],
                        seam_pass=passed, control=control, adv_total=float(traj[-1]), n_frames=len(span),
                        trajectory=traj, adjacent_advance=adjacent[lo:hi-1], adjacent_ncc=adjacent_ncc[lo:hi-1],
                        selection_log=evidence, pair_count=int(selected_pairs.sum()))
            yield span, prep

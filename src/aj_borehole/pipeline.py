"""Reconstruct from decoded video frames and retain observational provenance."""
from __future__ import annotations

from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from .wall_quality import assess_frame, depth_overlay_mask
from .dwell_fold import prep_x26
from .seam_gate import measure_advance, select_keyframes_depth
from .station_merge import merge as merge_stations
from .stitch import VARIANTS, stitch_v
from .fusion import seam_rows as panorama_seam_rows

BASELINE = dict(n_depth=50, W=480, min_advance=15, gate_margin=0.03)
SUPPORTED_VARIANTS = tuple(VARIANTS)
DEFAULT_SELECTION = "common"
ROWS, COLUMNS = BASELINE["n_depth"], BASELINE["W"]
# The existing overlap estimator needs an eight-row observation window.
MIN_STRIP_ROWS = 8


def consecutive(indices):
    """Keep frame indices from the decoder, including the positions of all gaps."""
    for _, group in groupby(enumerate(indices), key=lambda pair: pair[1] - pair[0]):
        yield [index for _, index in group]


def frame_geometry(frame, assessment):
    """Validate detected geometry before building the common radial grid."""
    if not assessment["usable"]:
        return None
    cx, cy, dark_edge = map(float, (assessment["cx"], assessment["cy"],
                                    assessment["wall_inner"]))
    height, width = frame.shape[:2]
    # Match the older 384 × 288 sampling margins as image-size fractions.
    edge_guard = min(height, width) / 288.0
    inner = dark_edge + edge_guard
    outer = min(cx, width - 1 - cx, cy, height - 1 - cy) - 3 * edge_guard
    if not 0 < inner < outer:
        return None
    return cx, cy, inner, outer


def render_run(frames, geometry, indices):
    """Render at equal inverse-radius increments, with no radius or center fallback."""
    lower = float(np.median([geometry[index][2] for index in indices]))
    upper = float(np.median([geometry[index][3] for index in indices]))
    theta = np.linspace(0, 2 * np.pi, COLUMNS, endpoint=False)
    radius = 1 / np.linspace(1 / lower, 1 / upper, ROWS)[:, None]
    strips, masks = [], []
    for index in indices:
        cx, cy, inner, outer = geometry[index]
        x = (cx + radius * np.cos(theta)).astype(np.float32)
        y = (cy + radius * np.sin(theta)).astype(np.float32)
        height, width = frames[index].shape[:2]
        valid = ((x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
                 & (radius >= inner - 1e-9) & (radius <= outer + 1e-9)
                 # Include the interpolation footprint adjacent to the depth label.
                 & ~depth_overlay_mask(x + 1, y + 1, frames[index].shape))
        strip = cv2.remap(frames[index], x, y, cv2.INTER_LINEAR)
        strip[~valid] = 0
        strips.append(strip)
        masks.append(valid)
    return strips, masks, (lower, upper)


def has_strip_support(mask):
    return np.count_nonzero(mask.mean(axis=1) >= 0.5) >= MIN_STRIP_ROWS


def sampling_runs(frames, geometry):
    ordered = [i for i, item in enumerate(geometry) if item is not None]
    for indices in consecutive(ordered):
        strips, masks, bounds = render_run(frames, geometry, indices)
        supported = [has_strip_support(mask) for mask in masks]
        pieces = groupby(range(len(indices)), key=supported.__getitem__)
        for has_support, positions in pieces:
            positions = list(positions)
            if has_support:
                yield ([indices[p] for p in positions], [strips[p] for p in positions],
                       [masks[p] for p in positions], bounds)
            else:
                # The whole run's shared grid missed this frame's visible annulus.
                # Preserve it on its own grid without asserting an inter-frame seam.
                for p in positions:
                    only = [indices[p]]
                    single_strip, single_mask, single_bounds = render_run(frames, geometry, only)
                    if has_strip_support(single_mask[0]):
                        yield only, single_strip, single_mask, single_bounds


def choose_keyframes(strips, masks):
    """Choose frames with the pairwise reference selector."""
    if len(strips) == 1:
        return [0], [(0, 0)], [], 0.0, 0.0
    advance, score = measure_advance(strips, masks)
    # A missing pair gets no advancement in a near-stationary run. The
    # current selector cannot seed a seam with a NaN.
    advance = np.nan_to_num(advance, nan=0)
    idx, off, gates = select_keyframes_depth(
        advance, score, strips, masks, BASELINE["min_advance"],
        margin=BASELINE["gate_margin"], verbose=False,
    )
    return (idx, [(0, 0), *off], [g["passed"] for g in gates],
            gates[0]["control"] if gates else 0.0, float(advance.sum()))


def prepare_blocks(strips, masks, selection):
    """Yield continuous strip positions and the corresponding keyframe preparation."""
    if selection == "common":
        from .common_support import select_blocks
        for positions, preparation in select_blocks(
                strips, masks, min_advance=BASELINE["min_advance"], margin=BASELINE["gate_margin"]):
            yield positions, preparation, preparation
        return
    if selection != "pairwise":
        raise ValueError(selection)
    idx, off, passed, ctrl, advance = choose_keyframes(strips, masks)
    raw = dict(strips=strips, masks=masks, kf_idx=idx, kf_off=off,
               seam_pass=passed, control=ctrl, adv_total=advance, n_frames=len(strips))
    standard = merge_stations(raw, verbose=False) if len(idx) > 1 else raw
    yield list(range(len(strips))), raw, standard


def prepare_frames(frames, *, assessor=None, selection=DEFAULT_SELECTION):
    """Verify wall observations, sample strips and select keyframes."""
    if selection not in {"common", "pairwise"}:
        raise ValueError(selection)
    if assessor is None:
        assessor = assess_frame
    assessments = [assessor(frame) for frame in frames]
    geometry = [frame_geometry(frame, verdict)
                for frame, verdict in zip(frames, assessments)]
    evidence = [
        {"frame": i, "cx": decision["cx"], "cy": decision["cy"], "r": decision["r"],
         "wall_inner": decision["wall_inner"], "reason": decision["reason"],
         "wall_verified": bool(decision["usable"]), "strip_supported": False,
         "wall_evidence": decision.get("evidence", {})}
        for i, decision in enumerate(assessments)
    ]
    product = []
    for group_indices, group_strips, group_masks, bounds in sampling_runs(frames, geometry):
        for key, mask in zip(group_indices, group_masks):
            evidence[key]["strip_supported"] = True
            evidence[key]["valid_pixels"] = int(mask.sum())
        for positions, raw, standard in prepare_blocks(group_strips, group_masks, selection):
            indices = [group_indices[i] for i in positions]
            product.append(dict(frame_span=(indices[0], indices[-1]), frames=indices,
                                keyframes=[indices[i] for i in standard["kf_idx"]],
                                radius_bounds=bounds, methods={},
                                strips=raw["strips"], masks=raw["masks"],
                                keyframe_preparation=dict(initial=raw, standard=standard)))
    for row, bounds in zip(evidence, geometry):
        if row["wall_verified"] and not row["strip_supported"]:
            row["reason"] = ("no_cylindrical_sampling_domain" if bounds is None
                             else "not_enough_sampled_wall")
    return evidence, product


def reconstruct_frames(frames, variants=("FULL",), *, assessor=None, variant_overrides=None,
                       selection=DEFAULT_SELECTION):
    """Run the same frame-to-panorama path used by the command line."""
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("Supply at least one distinct reconstruction variant.")
    if selection != "pairwise" and "X26" in variants:
        raise ValueError("The X26 station baseline uses --selection pairwise.")
    variant_overrides = variant_overrides or {}
    evidence, products = prepare_frames(frames, assessor=assessor, selection=selection)
    for block in products:
        raw = block["keyframe_preparation"]["initial"]
        standard = block["keyframe_preparation"]["standard"]
        alignment_cache = {}
        for variant in variants:
            preparation = (prep_x26(raw, verbose=False)
                           if variant == "X26" and len(raw["kf_idx"]) > 1 else standard)
            config = {key: value for key, value in VARIANTS[variant].items() if key != "desc"}
            config.update(variant_overrides.get(variant, {}))
            block["methods"][variant] = stitch_prepared(
                preparation, block["frames"], alignment_cache=alignment_cache, **config)
        block["keyframes"] = sorted({
            key for method in block["methods"].values() for key in method["stats"]["kf_idx"]
        })
    return evidence, products


def stitch_prepared(prep, source_indices, **config):
    """Fuse one variant and attach source indices and seam evidence."""
    result = stitch_v(prep, **config)
    result["pano"][result["pmask"] <= 0.5] = 0
    result["stats"]["kf_idx"] = [source_indices[i] for i in prep["kf_idx"]]
    result["prep"] = prep
    result["seams"] = seam_metadata(result, prep, source_indices)
    return result


def decode_section(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot open video {video}")
    try:
        fps, frames = cap.get(cv2.CAP_PROP_FPS), []
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if not frames or (expected > 0 and len(frames) != expected):
            raise OSError(f"Decoded frame count does not match the video header {video}: {len(frames)}/{expected}")
        return fps, frames
    finally:
        cap.release()


def encode_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode PNG {path}")
    path.write_bytes(data.tobytes())


def seam_metadata(result, prep, source_indices):
    """Report prior and applied seam geometry in original frame coordinates."""
    keys = [source_indices[i] for i in prep["kf_idx"]]
    positions = panorama_seam_rows(result["offs"], result["heights"])
    info = result["est_log"] or []
    corrections = result["used"] or []
    residuals = iter(result["info"]["residual_per_seam"])
    seams = []
    for i, (a, b, row) in enumerate(zip(keys, keys[1:], positions)):
        gate_passed = bool(prep["seam_pass"][i])
        seam = dict(index=i, from_frame=a, to_frame=b, row=row,
                    prior_offset=tuple(int(x) for x in prep["kf_off"][i + 1]),
                    applied_offset=tuple(int(x) for x in result["offs"][i + 1]),
                    gate_passed=gate_passed,
                    common_pixels=result["stats"]["residual_support_per_seam"][i],
                    alignment=info[i] if i < len(info) else None,
                    correction=corrections[i] if i < len(corrections) else None)
        seam["residual"] = next(residuals, None) if gate_passed and seam["common_pixels"] else None
        seams.append(seam)
    return seams

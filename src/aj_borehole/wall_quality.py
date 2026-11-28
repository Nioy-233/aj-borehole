"""Assess whether an AJ frame has a measurable dark core and usable borehole wall."""

import cv2
import numpy as np

from .center_recovery import detect_dark_core

QUALITY_VERSION = "aj-wall-9"
SECTORS = 16
AZIMUTHS = np.arange(SECTORS * 6, dtype=np.float32) * (2 * np.pi / (SECTORS * 6))
COSINES = np.cos(AZIMUTHS)
SINES = np.sin(AZIMUTHS)


def depth_overlay_mask(xmap, ymap, shape):
    """True where a remap would sample the AJ device's depth annotation."""
    height, width = shape[:2]
    return (xmap >= width * 0.745) & (ymap >= height * 0.883)


def _basin_extent(soft_gray, x, y, cutoff):
    """Measure the component containing the proposed core at one gray level."""
    darkness = (soft_gray <= cutoff).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(darkness, connectivity=8)
    label = labels[round(y), round(x)]
    if label == 0:
        return None
    height, width = soft_gray.shape
    left, top, box_width, box_height, area = stats[label]
    extent = min(left, top, width - left - box_width, height - top - box_height)
    ys, xs = np.nonzero(labels == label)
    radius_90 = float(np.percentile(np.hypot(xs - x, ys - y), 90))
    shift = float(np.hypot(*(centers[label] - (x, y))))
    return extent, radius_90, shift, np.sqrt(area / np.pi)


def _closed_basin(soft_gray, x, y, radius, core_level, wall_level):
    """Separate a dark core with a thin shadow connection from open foreground shadows."""
    contrast = wall_level - core_level
    outer = _basin_extent(soft_gray, x, y, core_level + 0.32 * contrast)
    if outer is None:
        return False
    margin = 0.01 * min(soft_gray.shape)
    extent, radius_90, shift, _ = outer
    if extent >= margin and radius_90 <= 1.35 * radius and shift <= 0.40 * radius:
        return True
    if radius_90 > 2.50 * radius:
        return False
    extreme_outer_shift = shift > 0.72 * radius or radius_90 > 2.05 * radius
    brighter = _basin_extent(soft_gray, x, y, core_level + 0.40 * contrast)
    if brighter is None or brighter[1] > 3.0 * radius:
        return False
    inner = _basin_extent(soft_gray, x, y, core_level + 0.09 * contrast)
    if inner is None:
        return False
    extent, radius_90, shift, area_radius = inner
    if extreme_outer_shift:
        # A strong illumination gradient can move the large component far
        # away. In that case the inner component must be particularly compact.
        return (extent >= margin and radius_90 <= radius
                and shift <= 0.22 * radius and area_radius >= 0.45 * radius)
    return (extent >= margin and radius_90 <= 1.24 * radius
            and shift <= 0.34 * radius and area_radius >= 0.45 * radius)


def _outer_wall_contrast(smoothed, x, y, radius, core_level):
    """Test broad wall support relative to the current exposure beyond a local edge."""
    height, width = smoothed.shape
    step = max(1, round(min(height, width) / 72))
    blurred = cv2.GaussianBlur(smoothed, (0, 0), max(0.8, min(height, width) / 108))
    yy, xx = np.ogrid[:height:step, :width:step]
    # Compare only inside the illuminated lens field and away from the OSD.
    camera = ((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2 < 0.93**2
    available = camera & ~depth_overlay_mask(xx, yy, blurred.shape)
    r2 = (xx - x) ** 2 + (yy - y) ** 2
    exterior = available & (r2 >= (1.08 * radius) ** 2) & (r2 <= (2.0 * radius) ** 2)
    if not exterior.any():
        return 0.0
    sampled = blurred[::step, ::step]
    dark_rim = float(np.percentile(sampled[exterior], 20)) - core_level
    exposure = float(np.percentile(sampled[available], 80)) - core_level
    return dark_rim / max(exposure, 1.0)


def _assess_wall(gray, smoothed, wall_texture, gradients, candidate, crossing_fraction=0.5):
    """Measure persistent dark-to-bright transitions and wall texture by sector."""
    height, width = gray.shape
    x, y = candidate["cx"], candidate["cy"]
    short_side = min(height, width)
    fov = min(x, width - 1 - x, y, height - 1 - y)
    edge_margin = 0.01 * short_side
    limit = fov - edge_margin
    if limit <= 0.27 * short_side:
        return None, "wall_outside_view", {}

    radial_step = short_side / 144.0
    radii = np.arange(radial_step, limit, radial_step, dtype=np.float32)
    xmap = x + radii[:, None] * COSINES
    ymap = y + radii[:, None] * SINES
    # The AJ depth overlay lives in the bottom-right image corner.
    overlay = depth_overlay_mask(xmap, ymap, gray.shape)
    polar = cv2.remap(smoothed, xmap, ymap, cv2.INTER_LINEAR)
    texture = cv2.remap(wall_texture, xmap, ymap, cv2.INTER_LINEAR)
    brightness = np.median(polar.reshape(len(radii), SECTORS, -1), axis=2)
    intact = ~overlay.reshape(len(radii), SECTORS, -1).any(axis=2)

    core_depth = max(3, round(0.025 * short_side / radial_step))
    inside = np.median(brightness[:core_depth], axis=0)
    outside_depth = max(6, round(0.08 * short_side / radial_step))
    outside = np.median(brightness[-outside_depth:], axis=0)
    available = intact[-outside_depth:].all(axis=0)
    rise = outside - inside
    bright = (rise >= np.maximum(4.0, outside * 0.20)) & available
    needed = 12
    if np.count_nonzero(bright) < needed:
        return None, "weak_radial_contrast", {"bright_sectors": int(bright.sum())}

    crossing = brightness >= inside + crossing_fraction * rise
    # Find the innermost radius where a short run stays above the dark core.
    run = 4
    sustained = np.logical_and.reduce([crossing[j:len(radii) - run + j + 1] for j in range(run)])
    has_crossing = sustained.any(axis=0)
    edge_indices = np.argmax(sustained, axis=0)
    edge_radii = radii[edge_indices]
    wall_depth = 0.06 * short_side
    sufficiently_wide = (limit - edge_radii) >= wall_depth
    sectors = bright & has_crossing & sufficiently_wide
    if np.count_nonzero(sectors) < needed:
        return None, "wall_too_narrow", {"wide_sectors": int(sectors.sum())}

    q25, q50, q75 = np.percentile(edge_radii[sectors], (25, 50, 75))
    ring_geometry = {"edge_p25": float(q25), "edge_p50": float(q50), "edge_p75": float(q75)}
    # Small scattered spots and cracks can be dark and textured, but do not
    # produce a broad, continuous dark basin at the scale of AJ's lens.
    if q50 < 0.10 * short_side or q75 - q25 > 0.90 * q50:
        return None, "inconsistent_dark_basin", ring_geometry

    # A real opening yields outward gradients in separated sectors. Texture
    # alone also occurs on debris, the drill cage and nearby out-of-hole objects.
    gradient_x, gradient_y = gradients
    polar_x = cv2.remap(gradient_x, xmap, ymap, cv2.INTER_LINEAR)
    polar_y = cv2.remap(gradient_y, xmap, ymap, cv2.INTER_LINEAR)
    outward = polar_x * COSINES + polar_y * SINES
    tangential = polar_y * COSINES - polar_x * SINES
    boundary_rows = (radii >= 0.70 * q50) & (radii <= 1.30 * q50)
    aligned = outward[boundary_rows] >= np.maximum(np.abs(tangential[boundary_rows]), 0.3)
    sector_votes = aligned.reshape(-1, SECTORS, 6).mean(axis=(0, 2))
    directional = (sector_votes >= 0.41) & available
    ring_geometry.update(outward_sectors=int(directional.sum()),
                         directional_median=float(np.median(sector_votes)))
    if q50 < 0.16 * short_side:
        strong_support = 13
    elif q75 - q25 <= 0.24 * q50:
        # Consistent crossing radii compensate for weaker gradient votes on
        # the heavily shaded side of a broad, visible annulus.
        strong_support = 6
    elif q50 >= 0.60 * limit and q75 - q25 <= 0.50 * q50:
        # Much of the radial-gradient band lies outside the common view when
        # a large core occupies most of it. Retain the independent sector
        # contrast, width, texture and closure checks for that narrower wall.
        strong_support = 8
    else:
        strong_support = 10
    if directional.sum() < strong_support:
        return None, "no_outward_wall_structure", ring_geometry

    texture = texture.reshape(len(radii), SECTORS, -1)
    textured = []
    values = []
    for index in np.flatnonzero(sectors):
        wall_rows = (radii >= edge_radii[index] + 0.035 * short_side) & intact[:, index]
        if wall_rows.sum() < run:
            continue
        energy = float(np.percentile(texture[wall_rows, index], 70))
        values.append(energy)
        if energy >= 1.35:
            textured.append(index)
    evidence = {
        "bright_sectors": int(bright.sum()),
        "wide_sectors": int(sectors.sum()),
        "textured_sectors": len(textured),
        "texture_median": float(np.median(values)) if values else 0.0,
        **ring_geometry,
    }
    if len(textured) < 8:
        return None, "no_wall_texture", evidence

    low_radius = radii < 0.32 * q50
    outer_radius = radii > min(q50 + 0.042 * short_side, limit - 0.052 * short_side)
    core_level = float(np.median(polar[low_radius]))
    wall_level = float(np.median(polar[outer_radius[:, None] & ~overlay]))
    if not _closed_basin(smoothed, x, y, q50, core_level, wall_level):
        return None, "dark_area_open_to_border", evidence
    if evidence["directional_median"] < 0.55:
        # A dim core can be genuine, but a blown-out patch beside a dark lens
        # deposit does not provide wall contrast over the wider annulus.
        broader_contrast = _outer_wall_contrast(smoothed, x, y, q50, core_level)
        evidence["outer_contrast"] = broader_contrast
        if broader_contrast < 0.09:
            return None, "insufficient_outer_wall", evidence

    return float(q50), "usable_wall", evidence


def _threshold_candidates(gray):
    """Yield plausible centres from dark components even above the legacy area cap."""
    height, width = gray.shape
    short_side = min(height, width)
    # Omit the rounded frame corners and the depth-overlay text from segmentation.
    left, right = round(width * 0.12), round(width * 0.88)
    top, bottom = round(height * 0.08), round(height * 0.88)
    roi = gray[top:bottom, left:right]
    otsu, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresholds = {int(otsu), *(int(v) for v in np.percentile(roi, (5, 12, 25)))}
    minimum_area = np.pi * (short_side * 0.035) ** 2
    for value in sorted(thresholds):
        mask = (roi <= value).astype(np.uint8)
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        candidates = np.flatnonzero(areas >= minimum_area) + 1
        order = candidates[np.argsort(stats[candidates, cv2.CC_STAT_AREA])[-3:][::-1]]
        for i in order:
            x, y = centers[i] + (left, top)
            area = stats[i, cv2.CC_STAT_AREA]
            yield dict(cx=float(x), cy=float(y), r=float(np.sqrt(area / np.pi)))


def assess_frame(frame):
    """Return localization and strip eligibility for a decoded uint8 BGR frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 5)
    height, width = gray.shape
    central = blurred[round(height * 0.11):round(height * 0.86),
                      round(width * 0.14):round(width * 0.86)]
    low, high = np.percentile(central, (10, 90))
    no_center = dict(cx=None, cy=None, r=None)
    if high < 8 or high - low < 5:
        return dict(no_center, usable=False, reason="dark_or_flat", wall_inner=None, evidence={})

    short_side = min(height, width)
    smoothed = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(1.0, short_side / 240))
    broader = cv2.GaussianBlur(smoothed, (0, 0), max(2.0, short_side / 72))
    wall_texture = np.abs(smoothed - broader)
    gradient_source = cv2.GaussianBlur(smoothed, (0, 0), max(2.0, short_side / 52))
    gradients = (cv2.Sobel(gradient_source, cv2.CV_32F, 1, 0, scale=0.125),
                 cv2.Sobel(gradient_source, cv2.CV_32F, 0, 1, scale=0.125))
    selected = detect_dark_core(frame, blurred)
    if selected is not None:
        edge, reason, evidence = _assess_wall(gray, smoothed, wall_texture, gradients, selected)
        if edge is not None:
            return dict(selected, usable=True, reason=reason, wall_inner=edge, evidence=evidence)
        for crossing_fraction in (0.65, 0.72):
            edge, candidate_reason, candidate_evidence = _assess_wall(
                gray, smoothed, wall_texture, gradients, selected, crossing_fraction)
            if edge is not None:
                return dict(selected, usable=True, reason=candidate_reason, wall_inner=edge,
                            evidence=candidate_evidence)
    else:
        reason, evidence = "no_dark_core", {}

    tested = [] if selected is None else [selected]
    for candidate in _threshold_candidates(blurred):
        x, y = candidate["cx"], candidate["cy"]
        # The maximum fully visible radius changes with the centre. Keep nearby
        # candidates if they shift the polar grid by at least half a radial step.
        if any(np.hypot(x - previous["cx"], y - previous["cy"]) < short_side / 288.0
               for previous in tested):
            continue
        tested.append(candidate)
        edge, candidate_reason, candidate_evidence = _assess_wall(gray, smoothed, wall_texture,
                                                                 gradients, candidate)
        if edge is not None:
            return dict(candidate, usable=True, reason=candidate_reason, wall_inner=edge,
                        evidence=candidate_evidence)
    # Illumination can shift the first visible edge to an inner shoulder in
    # some directions. Re-evaluate at brighter levels to find a shared boundary.
    for crossing_fraction in (0.65, 0.72):
        for candidate in tested:
            if candidate is selected:
                continue
            edge, candidate_reason, candidate_evidence = _assess_wall(
                gray, smoothed, wall_texture, gradients, candidate, crossing_fraction)
            if edge is not None:
                return dict(candidate, usable=True, reason=candidate_reason, wall_inner=edge,
                            evidence=candidate_evidence)
    return dict(selected or no_center, usable=False, reason=reason, wall_inner=None, evidence=evidence)

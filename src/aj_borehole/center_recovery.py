"""Find a dark-core candidate for AJ near the calibrated native resolution."""

import cv2
import numpy as np

from .center_geometry import edge_circle_center, _detect_component as legacy_detect

ANGLES = np.arange(48) * (2 * np.pi / 48)
SAMPLE_RADII = np.array([0.15, 0.30, 0.45, 1.23, 1.45, 1.62], dtype=np.float32)[:, None]
RADIAL_X = SAMPLE_RADII * np.cos(ANGLES)
RADIAL_Y = SAMPLE_RADII * np.sin(ANGLES)


def brightness_evidence(gray, x, y, radius):
    """Measure the dark-to-bright change around a proposed dark component."""
    sample_x = (x + radius * RADIAL_X).astype(np.float32)
    sample_y = (y + radius * RADIAL_Y).astype(np.float32)
    valid = ((sample_x >= 0) & (sample_x <= gray.shape[1] - 1)
             & (sample_y >= 0) & (sample_y <= gray.shape[0] - 1)).all(axis=0)
    if np.count_nonzero(valid) < len(ANGLES) / 2:
        return None
    samples = cv2.remap(gray, sample_x, sample_y, cv2.INTER_LINEAR)
    core = np.median(samples[:3, valid], axis=0)
    ring = np.median(samples[3:, valid], axis=0)
    return float(np.median(core)), float(np.median(ring)), float(np.percentile(ring - core, 25))


def recover_component(gray, roi, x_offset, y_offset, previous_core):
    """Separate an inner core from a component rejected by the old size limit."""
    lower_percentiles = np.percentile(roi, [2, 5, 10])
    otsu, otsu_mask = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, full_labels, full_stats, _ = cv2.connectedComponentsWithStats(otsu_mask, connectivity=8)
    for threshold in sorted({19, *(int(value) for value in lower_percentiles)}):
        if threshold >= otsu:
            break
        mask = (roi <= threshold).astype(np.uint8)
        n, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates = []
        for i in range(1, n):
            left, top, width, height, area = stats[i]
            radius = float(np.sqrt(area / np.pi))
            if not 15 <= radius <= 70:
                continue
            if (left <= 2 or top <= 2 or left + width >= roi.shape[1] - 2
                    or top + height >= roi.shape[0] - 2):
                continue
            segment = labels[top:top + height, left:left + width]
            iy, ix = np.argwhere(segment == i)[0]
            parent = full_labels[iy + top, ix + left]
            if full_stats[parent, cv2.CC_STAT_AREA] <= np.pi * 70 ** 2:
                continue
            cx, cy = centers[i] + (x_offset, y_offset)
            evidence = brightness_evidence(gray, cx, cy, radius)
            if evidence is None:
                continue
            center_gray, ring_gray, angular_contrast = evidence
            if (angular_contrast < 5 or 2 * center_gray > ring_gray
                    or center_gray + angular_contrast >= previous_core):
                continue
            candidates.append((center_gray, -angular_contrast, cx, cy, radius))
        if candidates:
            _, _, x, y, radius = min(candidates)
            return x, y, radius
    return None


def detect_dark_core(frame, gray):
    """Recover a smaller core when thresholding merges the core with a shadow."""
    incumbent = legacy_detect(frame)
    height, width = gray.shape
    x_offset = max(0, width // 2 - 120)
    y_offset = max(0, height // 2 - 120)
    roi = gray[y_offset:y_offset + 240, x_offset:x_offset + 240]
    previous_core = float("inf")
    if incumbent is not None:
        evidence = brightness_evidence(gray, incumbent["cx"], incumbent["cy"], incumbent["r"])
        if evidence is not None:
            previous_core = evidence[0]
            if previous_core <= np.percentile(roi, 5):
                return incumbent
    recovered = recover_component(gray, roi, x_offset, y_offset, previous_core)
    if recovered is None:
        return incumbent

    x, y, radius = recovered
    ring = edge_circle_center(frame, seed=(x, y))
    if ring is not None:
        (ring_x, ring_y), ring_radius, scatter, _, _ = ring
        if scatter <= 0.05 * ring_radius and np.hypot(ring_x - x, ring_y - y) <= 0.4 * ring_radius:
            x, y = ring_x, ring_y
    return dict(cx=float(x), cy=float(y), r=radius)

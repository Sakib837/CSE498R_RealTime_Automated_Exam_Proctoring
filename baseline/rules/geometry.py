"""Polygon geometry helpers for workspace breach detection."""

from __future__ import annotations

import numpy as np


def point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray-casting test: True if point lies inside polygon (inclusive of edges)."""
    x, y = float(point[0]), float(point[1])
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i, 0]), float(polygon[i, 1])
        xj, yj = float(polygon[j, 0]), float(polygon[j, 1])
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def point_near_polygon(point: np.ndarray, polygon: np.ndarray, margin_px: float) -> bool:
    """True if point is inside polygon or within margin_px of its boundary."""
    if point_in_polygon(point, polygon):
        return True
    if margin_px <= 0:
        return False
    n = len(polygon)
    px, py = float(point[0]), float(point[1])
    for i in range(n):
        ax, ay = float(polygon[i, 0]), float(polygon[i, 1])
        bx, by = float(polygon[(i + 1) % n, 0]), float(polygon[(i + 1) % n, 1])
        dist = _point_to_segment_dist(px, py, ax, ay, bx, by)
        if dist <= margin_px:
            return True
    return False


def _point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom < 1e-6:
        return float(np.hypot(px - ax, py - ay))
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
    proj_x = ax + t * abx
    proj_y = ay + t * aby
    return float(np.hypot(px - proj_x, py - proj_y))

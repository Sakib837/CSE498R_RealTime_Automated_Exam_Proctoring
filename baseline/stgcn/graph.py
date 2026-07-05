"""ST-GCN graph utilities for upper-body skeleton."""

from __future__ import annotations

import numpy as np

# MediaPipe Pose upper-body subset (11 joints) for ST-GCN
UPPER_BODY_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26]

# Skeleton edges for upper-body graph
UPPER_BODY_EDGES = [
    (0, 11), (0, 12),   # nose to shoulders
    (11, 13), (13, 15), # left arm
    (12, 14), (14, 16), # right arm
    (11, 12),           # shoulders
    (11, 23), (12, 24), # torso
    (23, 24), (23, 25), (24, 26),  # hips/legs anchor
]

NUM_NODES = len(UPPER_BODY_INDICES)
NUM_EDGES = len(UPPER_BODY_EDGES)


def build_adjacency(normalized: bool = True) -> np.ndarray:
    """Build (V, V) adjacency matrix for upper-body skeleton."""
    v = NUM_NODES
    adj = np.eye(v, dtype=np.float32)
    for i, j in UPPER_BODY_EDGES:
        ii = UPPER_BODY_INDICES.index(i) if i in UPPER_BODY_INDICES else None
        jj = UPPER_BODY_INDICES.index(j) if j in UPPER_BODY_INDICES else None
        if ii is None or jj is None:
            continue
        adj[ii, jj] = 1.0
        adj[jj, ii] = 1.0

    if normalized:
        deg = adj.sum(axis=1, keepdims=True)
        deg = np.where(deg > 0, deg, 1.0)
        adj = adj / deg
    return adj


def extract_upper_body(landmarks: np.ndarray) -> np.ndarray:
    """Extract (11, 3) upper-body landmarks from full (33, 3) pose."""
    return landmarks[UPPER_BODY_INDICES].astype(np.float32)

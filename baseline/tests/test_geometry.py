"""Tests for polygon geometry helpers."""

import numpy as np
import pytest

from baseline.rules.geometry import point_in_polygon, point_near_polygon


def test_point_inside_square():
    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    assert point_in_polygon(np.array([50, 50]), square)
    assert not point_in_polygon(np.array([150, 50]), square)


def test_point_near_polygon_outside_with_margin():
    square = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
    assert point_near_polygon(np.array([105, 50]), square, margin_px=10)
    assert not point_near_polygon(np.array([120, 50]), square, margin_px=5)

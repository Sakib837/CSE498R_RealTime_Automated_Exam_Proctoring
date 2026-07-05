"""Tests for ST-GCN model."""

import torch

from baseline.stgcn.graph import NUM_NODES, build_adjacency, extract_upper_body
from baseline.stgcn.model import STGCNClassifier


def test_adjacency_shape():
    adj = build_adjacency()
    assert adj.shape == (NUM_NODES, NUM_NODES)


def test_extract_upper_body():
    full = torch.randn(33, 3).numpy()
    upper = extract_upper_body(full)
    assert upper.shape == (NUM_NODES, 3)


def test_stgcn_forward_full():
    model = STGCNClassifier.ablation_config("full")
    b, t, v = 2, 30, NUM_NODES
    sk = torch.randn(b, t, v, 3)
    gz = torch.randn(b, t, 2)
    ob = torch.randn(b, t, 3)
    out = model(sk, gz, ob)
    assert out.shape == (2, 2)


def test_stgcn_ablation_skeleton_only():
    model = STGCNClassifier.ablation_config("skeleton")
    sk = torch.randn(1, 10, NUM_NODES, 3)
    out = model(sk, None, None)
    assert out.shape == (1, 2)

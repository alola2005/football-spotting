"""Checks that do not need gsf.py or the checkpoint: the temporal modules, heads
and the non-GSF part of the backbone against the real key list (keys file)."""
import ast
import os
import sys

import pytest
import timm
import torch
from torch import nn

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from tdeed.modules import (EDSGPMIXERLayers, FC2Layers, FCLayers,  # noqa: E402
                           apply_displacement, apply_displacement_loop)

KEYS = os.path.join(HERE, "..", "data", "keys_soccernetball1.txt")


def read_keys():
    out = {}
    for line in open(KEYS, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        name, shape = line.split(None, 1)
        out[name] = tuple(ast.literal_eval(shape.strip()))
    # The attached keys file lost its first line (temp_enc). inspect_all.txt
    # lists it ("598 tensors", group temp_enc = 0.037 M params = 100 * 368).
    out.setdefault("temp_enc", (100, 368))
    return out


def build_head_parts():
    m = nn.Module()
    m.temp_enc = nn.Parameter(torch.zeros(100, 368))
    m._temp_fine = EDSGPMIXERLayers(368, 100, num_layers=2, ks=9, k=4, concat=True)
    m._pred_fine = FC2Layers(368, [13, 18])
    m._pred_displ = FCLayers(368, 1)
    return m


def test_head_keys_match_checkpoint_exactly():
    ck = {k: v for k, v in read_keys().items()
          if k.startswith(("temp_enc", "_temp_fine", "_pred_"))}
    own = {k: tuple(v.shape) for k, v in build_head_parts().state_dict().items()}
    assert set(own) == set(ck), (sorted(set(own) ^ set(ck))[:10])
    assert {k: v for k, v in own.items() if v != ck[k]} == {}


def test_backbone_early_stages_match_timm():
    ck = {k[len("_features."):]: v for k, v in read_keys().items()
          if k.startswith(("_features.stem", "_features.s1", "_features.s2"))}
    net = timm.create_model("regnety_002", pretrained=False)
    own = {k: tuple(v.shape) for k, v in net.state_dict().items()
           if k.startswith(("stem", "s1", "s2"))}
    assert own == ck


def test_checkpoint_has_no_unexpected_top_level_groups():
    groups = {k.split(".")[0] for k in read_keys()}
    assert groups == {"temp_enc", "_features", "_temp_fine", "_pred_fine", "_pred_displ"}


def test_temporal_head_forward_shapes():
    m = build_head_parts().eval()
    x = torch.randn(2, 100, 368)
    with torch.no_grad():
        f = m._temp_fine(x)
        assert f.shape == (2, 100, 368)
        assert m._pred_fine(f).shape == (2, 100, 31)
        assert m._pred_displ(f).squeeze(-1).shape == (2, 100)


def test_displacement_vectorised_equals_original_loop():
    g = torch.Generator().manual_seed(0)
    pred = torch.softmax(torch.randn(3, 100, 13, generator=g), dim=2)
    displ = torch.randn(3, 100, generator=g) * 6            # includes negatives and out of range
    assert torch.equal(apply_displacement(pred, displ), apply_displacement_loop(pred, displ))

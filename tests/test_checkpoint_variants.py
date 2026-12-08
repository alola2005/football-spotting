"""All released checkpoint layouts: tensor counts seen by the inspector, config
read back from the weights, one-head models."""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from tdeed.model import Config, TDEED, infer_config, load_pretrained  # noqa: E402

# (name, config, number of tensors the inspector reported for the real file)
VARIANTS = [
    ("soccernetball1", Config(), 598),
    ("soccernet - small", Config(n_layers=3, head_sizes=(18,)), 664),
    ("soccernet", Config(feature_arch="rny008_gsf", n_layers=3, head_sizes=(18,)), 675),
    ("soccernetball", Config(feature_arch="rny008_gsf", head_sizes=(13, 18)), 609),
]


@pytest.mark.parametrize("name,cfg,n_tensors", VARIANTS)
def test_tensor_count_and_config_roundtrip(name, cfg, n_tensors):
    sd = TDEED(cfg).state_dict()
    assert len(sd) == n_tensors
    got = infer_config(sd)
    for f in ("feature_arch", "clip_len", "n_layers", "sgp_ks", "sgp_r", "head_sizes"):
        assert getattr(got, f) == getattr(cfg, f), f


def test_load_without_config_and_single_head_predict(tmp_path):
    cfg = Config(n_layers=3, sgp_ks=11, head_sizes=(18,))
    f = str(tmp_path / "one_head.pt")
    torch.save(TDEED(cfg).state_dict(), f)
    model = load_pretrained(f)                       # config read from the file
    assert model.cfg.n_layers == 3 and model.cfg.sgp_ks == 11
    clip = np.random.default_rng(0).integers(0, 256, (100, 64, 112, 3), dtype=np.uint8)
    out = model.predict(clip, head=1)                # head argument is ignored
    assert out.shape == (100, 17)
    assert np.array_equal(out, model.predict(clip, head=0))
    assert model.resolve_head(1) == 0

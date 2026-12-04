"""Full-model checks: every key and shape of the rebuilt model against the real
soccernetball1 key list, a forward pass, and a save/load round trip with
weights_only=True (the way load_pretrained reads the real checkpoint)."""
import ast
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from tdeed.model import Config, TDEED, load_pretrained  # noqa: E402

KEYS = os.path.join(HERE, "..", "data", "keys_soccernetball1.txt")


def read_keys():
    out = {}
    for line in open(KEYS, encoding="utf-8"):
        line = line.strip()
        if line:
            name, shape = line.split(None, 1)
            out[name] = tuple(ast.literal_eval(shape.strip()))
    out.setdefault("temp_enc", (100, 368))   # first line lost in the attached file
    return out


def own_shapes(model):
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


def test_every_key_and_shape_matches_checkpoint():
    ck = read_keys()
    own = own_shapes(TDEED(Config()))
    assert set(own) == set(ck), (sorted(set(own) - set(ck))[:5], sorted(set(ck) - set(own))[:5])
    bad = {k: (own[k], ck[k]) for k in own if own[k] != ck[k]}
    assert bad == {}, list(bad.items())[:5]
    assert len(ck) == 598                           # inspector: "598 tensors"


def test_parameter_count_matches_inspector():
    # The inspector summed every state-dict entry (BN running stats included).
    n = sum(v.numel() for v in TDEED(Config()).state_dict().values())
    assert abs(n / 1e6 - 12.339) < 0.001, n


def test_forward_and_predict_shapes():
    torch.manual_seed(0)
    m = TDEED(Config()).eval()
    clip = np.random.randint(0, 256, (100, 64, 112, 3), dtype=np.uint8)
    with torch.no_grad():
        logits, displ = m(torch.from_numpy(clip).permute(0, 3, 1, 2).unsqueeze(0).float())
    assert logits.shape == (1, 100, 31) and displ.shape == (1, 100)
    p = m.predict(clip)
    assert p.shape == (100, 12)
    assert (p >= 0).all() and (p <= 1).all()
    assert m.predict(clip, head=1).shape == (100, 17)
    assert np.allclose(p, m.predict(clip))          # deterministic in eval mode


def test_save_and_load_with_weights_only(tmp_path):
    torch.manual_seed(1)
    src = TDEED(Config()).eval()
    path = str(tmp_path / "ck.pt")
    torch.save(src.state_dict(), path)
    dst = load_pretrained(path)
    clip = np.random.randint(0, 256, (100, 64, 112, 3), dtype=np.uint8)
    assert np.allclose(src.predict(clip), dst.predict(clip), atol=1e-6)

"""T-DEED, inference only.

Adapted from the original T-DEED code (model/model.py): same layer names and
forward logic, so the released checkpoints load with strict=True. Removed:
training loop, augmentation, mixup, the unused head-switching code.

Input convention (same as the original): float tensor [B, T, 3, H, W], RGB,
values 0..255, T == clip_len.
"""
from dataclasses import dataclass
from typing import Tuple

import timm
import torch
from torch import nn

from .modules import EDSGPMIXERLayers, FC2Layers, FCLayers, apply_displacement

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)     # (sic) the original uses 0.225 for blue


@dataclass
class Config:
    """Settings of the released SoccerNetBall_challenge1 model (rny002_gsf)."""
    feature_arch: str = 'rny002_gsf'
    clip_len: int = 100
    n_layers: int = 2
    sgp_ks: int = 9
    sgp_r: int = 4
    radi_displacement: int = 4
    # output sizes of the heads, background included. Joint-trained checkpoints
    # (soccernetball*) have two heads, SNBAS 12+1 and SNAS 17+1; the SoccerNet-only
    # checkpoints (soccernet, soccernet - small) have one head, (18,).
    head_sizes: Tuple[int, ...] = (13, 18)


class TDEED(nn.Module):
    def __init__(self, cfg: Config = Config(), pretrained_backbone: bool = False):
        super().__init__()
        self.cfg = cfg
        name = {'rny002': 'regnety_002', 'rny008': 'regnety_008'}[cfg.feature_arch.split('_')[0]]
        features = timm.create_model(name, pretrained=pretrained_backbone)
        self._d = features.head.fc.in_features
        features.head.fc = nn.Identity()          # remove the classifier

        if cfg.feature_arch.endswith('_gsf'):
            from .shift import make_temporal_shift   # needs gsf.py
            make_temporal_shift(features, cfg.clip_len)
        self._features = features

        # learned positional encoding
        self.temp_enc = nn.Parameter(
            torch.normal(mean=0, std=1 / cfg.clip_len, size=(cfg.clip_len, self._d)))

        self._temp_fine = EDSGPMIXERLayers(self._d, cfg.clip_len, num_layers=cfg.n_layers,
                                           ks=cfg.sgp_ks, k=cfg.sgp_r, concat=True)
        if len(cfg.head_sizes) == 2:
            self._pred_fine = FC2Layers(self._d, list(cfg.head_sizes))
        elif len(cfg.head_sizes) == 1:
            self._pred_fine = FCLayers(self._d, cfg.head_sizes[0])
        else:
            raise ValueError("head_sizes must have 1 or 2 entries")
        if cfg.radi_displacement > 0:
            self._pred_displ = FCLayers(self._d, 1)

        # not saved in the checkpoint
        self.register_buffer('_mean', torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1),
                             persistent=False)
        self.register_buffer('_std', torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1),
                             persistent=False)

    def forward(self, x):
        """x: [B, T, 3, H, W] in 0..255 -> (logits [B, T, sum(head_sizes)], displ [B, T])."""
        x = x / 255.
        x = (x - self._mean) / self._std
        B, T, C, H, W = x.shape
        if T != self.cfg.clip_len:
            raise ValueError(f"clip length {T} != {self.cfg.clip_len}")
        feat = self._features(x.reshape(-1, C, H, W)).reshape(B, T, self._d)
        feat = feat + self.temp_enc.expand(B, -1, -1)
        feat = self._temp_fine(feat)
        displ = self._pred_displ(feat).squeeze(-1)
        return self._pred_fine(feat), displ

    def resolve_head(self, head: int) -> int:
        """Index into head_sizes: 0 or 1 for a two-head model, always 0 for one head."""
        if len(self.cfg.head_sizes) == 1:
            return 0
        if head not in (0, 1):
            raise ValueError("head must be 0 (ball) or 1 (soccernet)")
        return head

    @torch.no_grad()
    def predict(self, clip, head: int = 0):
        """clip: [T, H, W, 3] uint8/float RGB (or already [B, T, 3, H, W]).

        head 0 = ball actions (12 classes), head 1 = SoccerNet (17 classes).
        A single-head model (SoccerNet-only checkpoints) has only head 0 and
        ignores the argument: its one head is the SoccerNet one.
        Returns [T, n_classes] probabilities, background column removed, with
        each frame's scores moved to the frame of the predicted event.
        """
        self.eval()
        x = torch.as_tensor(clip)
        if x.dim() == 4:                                  # [T, H, W, 3]
            x = x.permute(0, 3, 1, 2).unsqueeze(0)
        x = x.float().to(next(self.parameters()).device)
        logits, displ = self(x)
        head = self.resolve_head(head)
        a = sum(self.cfg.head_sizes[:head])
        b = a + self.cfg.head_sizes[head]
        probs = torch.softmax(logits[:, :, a:b], dim=2)
        probs = apply_displacement(probs, displ)
        return probs[0, :, 1:].cpu().numpy()


def infer_config(state: dict) -> Config:
    """Work out the model settings from a checkpoint's tensors, so any released
    checkpoint can be loaded without knowing its config file.

    Read from the weights: clip length and feature size (temp_enc), number of
    layers (count of SGP-Mixer blocks), SGP kernel size and branching factor
    (kernel sizes of the first SGP block), number and size of the class heads,
    and whether a displacement head exists. Not stored in the weights: the
    displacement radius (unused at inference).
    """
    clip_len, d = state['temp_enc'].shape
    arch = {368: 'rny002_gsf', 768: 'rny008_gsf'}.get(d)
    if arch is None:
        raise ValueError(f"unknown feature size {d}; only RegNetY-002 (368) and -008 (768)")
    n_layers = len({k.split('.')[2] for k in state if k.startswith('_temp_fine._sgpMixer.')})
    ks = state['_temp_fine._sgp.0.psi.weight'].shape[-1]
    up = state['_temp_fine._sgp.0.convkw.weight'].shape[-1]
    r = None
    for cand in [x / 2 for x in range(2, 21)]:                 # 1.0 .. 10.0
        u = round((ks + 1) * cand)
        u = u + 1 if u % 2 == 0 else u
        if u == up:
            r = cand
            break
    if r is None:
        raise ValueError(f"cannot match SGP kernel sizes ks={ks}, up={up}")
    if '_pred_fine._fc1._fc_out.weight' in state:
        heads = (state['_pred_fine._fc1._fc_out.weight'].shape[0],
                 state['_pred_fine._fc2._fc_out.weight'].shape[0])
    elif '_pred_fine._fc_out.weight' in state:
        heads = (state['_pred_fine._fc_out.weight'].shape[0],)
    else:
        raise ValueError("no class head found in the checkpoint")
    displ = 3 if '_pred_displ._fc_out.weight' in state else 0
    return Config(feature_arch=arch, clip_len=int(clip_len), n_layers=n_layers,
                  sgp_ks=int(ks), sgp_r=int(r) if float(r).is_integer() else r,
                  radi_displacement=displ, head_sizes=heads)


def load_pretrained(path: str, cfg: Config = None, device: str = 'cpu') -> TDEED:
    """Build the model and load a released checkpoint, failing on ANY mismatch.

    Without `cfg` the settings are read from the checkpoint itself (infer_config).
    """
    state = torch.load(path, map_location='cpu', weights_only=True)
    if cfg is None:
        cfg = infer_config(state)
    model = TDEED(cfg)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
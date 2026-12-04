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
    # output sizes of the two heads, background included: SNBAS 12+1, SNAS 17+1
    head_sizes: Tuple[int, int] = (13, 18)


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
        self._pred_fine = FC2Layers(self._d, list(cfg.head_sizes))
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

    @torch.no_grad()
    def predict(self, clip, head: int = 0):
        """clip: [T, H, W, 3] uint8/float RGB (or already [B, T, 3, H, W]).

        head 0 = ball actions (12 classes), head 1 = SoccerNet (17 classes).
        Returns [T, n_classes] probabilities, background column removed, with
        each frame's scores moved to the frame of the predicted event.
        """
        self.eval()
        x = torch.as_tensor(clip)
        if x.dim() == 4:                                  # [T, H, W, 3]
            x = x.permute(0, 3, 1, 2).unsqueeze(0)
        x = x.float().to(next(self.parameters()).device)
        logits, displ = self(x)
        a = 0 if head == 0 else self.cfg.head_sizes[0]
        b = a + self.cfg.head_sizes[head]
        probs = torch.softmax(logits[:, :, a:b], dim=2)
        probs = apply_displacement(probs, displ)
        return probs[0, :, 1:].cpu().numpy()


def load_pretrained(path: str, cfg: Config = Config(), device: str = 'cpu') -> TDEED:
    """Build the model and load a released checkpoint, failing on ANY mismatch."""
    model = TDEED(cfg)
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()

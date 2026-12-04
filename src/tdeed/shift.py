"""Insert Gate-Shift-Fuse (GSF) into a timm RegNet backbone.

Adapted from the original T-DEED code (model/shift.py), which itself adapts
https://github.com/mit-han-lab/temporal-shift-module. Only the path used by
the released models is kept: timm RegNet + 'gsf'. Layer names are unchanged so
checkpoints load. Needs gsf.py (the _GSF module) next to this file.
"""
import math

import timm
from torch import nn
import torch

from .gsf import _GSF


def make_temporal_shift(net, clip_len):
    """Wrap conv1 of every block in stages s3 and s4 with a GatedShift."""
    if not isinstance(net, timm.models.regnet.RegNet):
        raise NotImplementedError('Unsupported architecture')

    def wrap_stage(stage):
        for block in stage.children():
            block.conv1 = GatedShift(block.conv1, n_segment=clip_len, n_div=4)

    # Only the last 2 stages have temporal shift
    wrap_stage(net.s3)
    wrap_stage(net.s4)


class GatedShift(nn.Module):
    def __init__(self, net, n_segment, n_div):
        super().__init__()
        channels = net.conv.in_channels            # timm ConvBnAct / ConvNormAct
        self.fold_dim = math.ceil(channels // n_div / 4) * 4
        # 100% channel ratio, as only the first fold_dim channels are passed in
        self.gs = _GSF(self.fold_dim, n_segment, 100)
        self.net = net
        self.n_segment = n_segment

    def forward(self, x):
        y = torch.zeros_like(x)
        y[:, :self.fold_dim, :, :] = self.gs(x[:, :self.fold_dim, :, :])
        y[:, self.fold_dim:, :, :] = x[:, self.fold_dim:, :, :]
        return self.net(y)

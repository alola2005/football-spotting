"""Temporal modules and heads of T-DEED (inference subset).

Adapted from the original T-DEED code (Xarles et al., CVsports 2024,
https://github.com/arturxe2/T-DEED), file model/modules.py. Layer names and
forward logic are kept identical so the released checkpoints load with
strict=True. Removed: training helpers (optimizer, loss utilities), the unused
SGPBlock modes (only 'normal' is used by the released models).

License: GPL-3.0 (original repository); see THIRD_PARTY_NOTICES.md.
"""
import math

import torch
import torch.nn as nn


class EDSGPMIXERLayers(nn.Module):
    def __init__(self, feat_dim, clip_len, num_layers=1, ks=3, k=2, k_factor=2, concat=True):
        super().__init__()
        self.num_layers = num_layers
        self.tot_layers = num_layers * 2 + 1
        self._sgp = nn.ModuleList(
            SGPBlock(feat_dim, kernel_size=ks, k=k, init_conv_vars=0.1)
            for _ in range(self.tot_layers))
        self._pooling = nn.ModuleList(
            nn.AdaptiveMaxPool1d(output_size=math.ceil(clip_len / (k_factor ** (i + 1))))
            for i in range(num_layers))
        self._sgpMixer = nn.ModuleList(
            SGPMixer(feat_dim, kernel_size=ks, k=k, init_conv_vars=0.1,
                     t_size=math.ceil(clip_len / (k_factor ** i)), concat=concat)
            for i in range(num_layers))

    def forward(self, x):
        store_x = []  # intermediate outputs, used as skip connections
        # Downsample
        x = x.permute(0, 2, 1)
        for i in range(self.num_layers):
            x = self._sgp[i](x)
            store_x.append(x)
            x = self._pooling[i](x)

        # Intermediate
        x = self._sgp[self.num_layers](x)

        # Upsample
        for i in range(self.num_layers):
            x = self._sgpMixer[-(i + 1)](x=x, z=store_x[-(i + 1)])
            x = self._sgp[self.num_layers + i + 1](x)
        x = x.permute(0, 2, 1)
        return x


class SGPBlock(nn.Module):
    def __init__(self, n_embd, kernel_size=3, k=1.5, group=1, n_out=None,
                 n_hidden=None, act_layer=nn.GELU, init_conv_vars=0.1):
        super().__init__()
        self.kernel_size = kernel_size
        if n_out is None:
            n_out = n_embd

        self.ln = LayerNorm(n_embd)
        self.gn = nn.GroupNorm(16, n_embd)

        assert kernel_size % 2 == 1
        # add 1 to avoid having the same size as the instant-level branch
        up_size = round((kernel_size + 1) * k)
        up_size = up_size + 1 if up_size % 2 == 0 else up_size

        self.psi = nn.Conv1d(n_embd, n_embd, kernel_size, stride=1, padding=kernel_size // 2, groups=n_embd)
        self.fc = nn.Conv1d(n_embd, n_embd, 1, stride=1, padding=0, groups=n_embd)
        self.convw = nn.Conv1d(n_embd, n_embd, kernel_size, stride=1, padding=kernel_size // 2, groups=n_embd)
        self.convkw = nn.Conv1d(n_embd, n_embd, up_size, stride=1, padding=up_size // 2, groups=n_embd)
        self.global_fc = nn.Conv1d(n_embd, n_embd, 1, stride=1, padding=0, groups=n_embd)

        if n_hidden is None:
            n_hidden = 4 * n_embd
        self.mlp = nn.Sequential(
            nn.Conv1d(n_embd, n_hidden, 1, groups=group),
            act_layer(),
            nn.Conv1d(n_hidden, n_out, 1, groups=group),
        )
        self.act = act_layer()
        self.reset_params(init_conv_vars=init_conv_vars)

    def reset_params(self, init_conv_vars=0):
        for m in (self.psi, self.fc, self.convw, self.convkw, self.global_fc):
            torch.nn.init.normal_(m.weight, 0, init_conv_vars)
            torch.nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: B, C, T
        out = self.ln(x)
        psi = self.psi(out)
        fc = self.fc(out)
        convw = self.convw(out)
        convkw = self.convkw(out)
        phi = torch.relu(self.global_fc(out.mean(dim=-1, keepdim=True)))
        # fc * phi: instant level; (convw + convkw) * psi: window level
        out = fc * phi + (convw + convkw) * psi + out
        out = x + out
        out = out + self.mlp(self.gn(out))  # FFN
        return out


class SGPMixer(nn.Module):
    def __init__(self, n_embd, kernel_size=3, k=1.5, group=1, n_out=None,
                 n_hidden=None, act_layer=nn.GELU, init_conv_vars=0.1,
                 t_size=0, concat=True):
        super().__init__()
        self.kernel_size = kernel_size
        self.concat = concat
        if n_out is None:
            n_out = n_embd

        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)
        self.gn = nn.GroupNorm(16, n_embd)

        assert kernel_size % 2 == 1
        up_size = round((kernel_size + 1) * k)
        up_size = up_size + 1 if up_size % 2 == 0 else up_size

        self.psi1 = nn.Conv1d(n_embd, n_embd, kernel_size, stride=1, padding=kernel_size // 2, groups=n_embd)
        self.psi2 = nn.Conv1d(n_embd, n_embd, kernel_size=kernel_size, stride=1, padding=kernel_size // 2, groups=n_embd)
        self.convw1 = nn.Conv1d(n_embd, n_embd, kernel_size, stride=1, padding=kernel_size // 2, groups=n_embd)
        self.convkw1 = nn.Conv1d(n_embd, n_embd, up_size, stride=1, padding=up_size // 2, groups=n_embd)
        self.convw2 = nn.Conv1d(n_embd, n_embd, kernel_size, stride=1, padding=kernel_size // 2, groups=n_embd)
        self.convkw2 = nn.Conv1d(n_embd, n_embd, up_size, stride=1, padding=up_size // 2, groups=n_embd)

        self.fc1 = nn.Conv1d(n_embd, n_embd, 1, stride=1, padding=0, groups=n_embd)
        self.global_fc1 = nn.Conv1d(n_embd, n_embd, 1, stride=1, padding=0, groups=n_embd)
        self.fc2 = nn.Conv1d(n_embd, n_embd, 1, stride=1, padding=0, groups=n_embd)
        self.global_fc2 = nn.Conv1d(n_embd, n_embd, 1, stride=1, padding=0, groups=n_embd)

        self.upsample = nn.Upsample(size=t_size, mode='linear', align_corners=True)

        if n_hidden is None:
            n_hidden = 4 * n_embd
        self.mlp = nn.Sequential(
            nn.Conv1d(n_embd, n_hidden, 1, groups=group),
            act_layer(),
            nn.Conv1d(n_hidden, n_out, 1, groups=group),
        )
        if self.concat:
            self.concat_fc = nn.Conv1d(n_embd * 6, n_embd, 1, groups=group)

        self.act = act_layer()
        self.reset_params(init_conv_vars=init_conv_vars)

    def reset_params(self, init_conv_vars=0):
        for m in (self.psi1, self.psi2, self.convw1, self.convkw1, self.convw2,
                  self.convkw2, self.fc1, self.fc2, self.global_fc1, self.global_fc2):
            torch.nn.init.normal_(m.weight, 0, init_conv_vars)
            torch.nn.init.constant_(m.bias, 0)
        if self.concat:
            torch.nn.init.normal_(self.concat_fc.weight, 0, init_conv_vars)
            torch.nn.init.constant_(self.concat_fc.bias, 0)

    def forward(self, x, z):
        # x: coarse features from below, z: skip connection (B, C, T)
        z = self.ln1(z)
        x = self.ln2(x)
        x = self.upsample(x)
        psi1 = self.psi1(z)
        psi2 = self.psi2(x)
        convw1 = self.convw1(z)
        convkw1 = self.convkw1(z)
        convw2 = self.convw2(x)
        convkw2 = self.convkw2(x)
        # instant level branches
        fc1 = self.fc1(z)
        fc2 = self.fc2(x)
        phi1 = torch.relu(self.global_fc1(z.mean(dim=-1, keepdim=True)))
        phi2 = torch.relu(self.global_fc2(x.mean(dim=-1, keepdim=True)))

        out1 = (convw1 + convkw1) * psi1
        out2 = (convw2 + convkw2) * psi2
        out3 = fc1 * phi1
        out4 = fc2 * phi2

        if self.concat:
            out = torch.cat((out1, out2, out3, out4, z, x), dim=1)
            out = self.act(self.concat_fc(out))
        else:
            out = out1 + out2 + out3 + out4 + z + x

        out = out + self.mlp(self.gn(out))  # FFN
        return out


class LayerNorm(nn.Module):
    """LayerNorm over the channel dim for inputs of shape B, C, T."""

    def __init__(self, num_channels, eps=1e-5, affine=True, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {'device': device, 'dtype': dtype}
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.weight = nn.Parameter(torch.ones([1, num_channels, 1], **factory_kwargs))
            self.bias = nn.Parameter(torch.zeros([1, num_channels, 1], **factory_kwargs))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        assert x.dim() == 3
        assert x.shape[1] == self.num_channels
        mu = torch.mean(x, dim=1, keepdim=True)
        res_x = x - mu
        sigma = torch.mean(res_x ** 2, dim=1, keepdim=True)
        out = res_x / torch.sqrt(sigma + self.eps)
        if self.affine:
            out *= self.weight
            out += self.bias
        return out


class FCLayers(nn.Module):
    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self._fc_out = nn.Linear(feat_dim, num_classes)
        self.dropout = nn.Dropout()

    def forward(self, x):
        batch_size, clip_len, _ = x.shape
        return self._fc_out(self.dropout(x).reshape(batch_size * clip_len, -1)).view(
            batch_size, clip_len, -1)


class FC2Layers(nn.Module):
    """Two heads side by side: _fc1 and _fc2 (e.g. ball actions and SoccerNet)."""

    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self._fc1 = FCLayers(feat_dim, num_classes[0])
        self._fc2 = FCLayers(feat_dim, num_classes[1])

    def forward(self, x):
        return torch.cat([self._fc1(x), self._fc2(x)], dim=2)


def apply_displacement(pred, displ):
    """Move each frame's class scores to the frame where the event is predicted.

    pred: [B, T, C] probabilities. displ: [B, T] predicted offsets in frames.
    Frame t votes for frame clamp(t - round(displ), 0, T - 1); where several
    frames vote for the same target, the elementwise maximum is kept.
    Vectorised version of the original loop (process_prediction).
    """
    B, T, C = pred.shape
    shift = displ.round().int()
    t = torch.arange(T, device=pred.device).unsqueeze(0)
    target = (t - shift).clamp(0, T - 1).long()                 # [B, T]
    out = torch.zeros_like(pred)
    out.scatter_reduce_(1, target.unsqueeze(-1).expand(-1, -1, C), pred,
                        reduce='amax', include_self=True)
    return out


def apply_displacement_loop(pred, displ):
    """Original loop version, kept only so the tests can compare against it."""
    aux = torch.zeros_like(pred)
    for b in range(pred.shape[0]):
        for t in range(pred.shape[1]):
            d = displ[b, t].round().int()
            idx = max(0, min(pred.shape[1] - 1, t - d))
            aux[b, idx] = torch.maximum(aux[b, idx], pred[b, t])
    return aux

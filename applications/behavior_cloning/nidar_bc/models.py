"""Retained NIDAR BC routines. See SOURCE_PROVENANCE.json."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from types import SimpleNamespace

class BCRNN(nn.Module):
    def __init__(self, in_channels: int, action_dim: int = 7):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            # Preserve coarse target/hand layout. A 1x1 global pool removes
            # the spatial signal needed to convert images into manipulation actions.
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.visual_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.GRU(256, 256, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Linear(128, action_dim))

    def forward(self, x):
        batch, steps, channels, height, width = x.shape
        encoded = self.visual_projection(self.encoder(x.reshape(batch * steps, channels, height, width)))
        sequence = encoded.reshape(batch, steps, -1)
        hidden, _ = self.rnn(sequence)
        return self.head(hidden[:, -1])

class ModulatedBCRNN(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.base = backbone.BCRNN(5)
        self.conditioner = nn.Sequential(nn.Conv2d(1, 32, 3, stride=2, padding=1),
                                         nn.ReLU(), nn.Conv2d(32, 512, 1))
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, x):
        batch, steps, _, height, width = x.shape
        frames = x.reshape(batch * steps, 6, height, width)
        encoded = self.base.encoder(frames[:, :5])
        aux = F.adaptive_avg_pool2d(frames[:, 5:6], (8, 8))
        scale, shift = self.conditioner(aux).chunk(2, dim=1)
        encoded = encoded * (1 + 0.1 * torch.tanh(scale)) + 0.1 * torch.tanh(shift)
        projected = self.base.visual_projection(encoded).reshape(batch, steps, -1)
        sequence, _ = self.base.rnn(projected)
        return self.base.head(sequence[:, -1])

class RResidualBCRNN(nn.Module):
    amplitude = 0.05

    def __init__(self, backbone):
        super().__init__()
        self.policy = ModulatedBCRNN(backbone)
        self.policy.requires_grad_(False)
        self.policy.eval()
        self.residual = nn.Sequential(nn.Conv2d(1, 32, 3, stride=2, padding=1),
                                      nn.ReLU(), nn.Conv2d(32, 512, 1, bias=False))
        nn.init.zeros_(self.residual[-1].weight)

    def train(self, mode=True):
        super().train(mode)
        self.policy.eval()
        return self

    def _actions(self, features, batch, steps, training_gradient=False):
        projected = self.policy.base.visual_projection(features).reshape(batch, steps, -1)
        # Frozen eval-mode cuDNN GRUs cannot backpropagate into their inputs.
        # Native GRU autograd is used only for adapter training; inference retains
        # the original cuDNN path. Neither path updates any baseline parameters.
        if training_gradient:
            with torch.backends.cudnn.flags(enabled=False):
                sequence, _ = self.policy.base.rnn(projected)
        else:
            sequence, _ = self.policy.base.rnn(projected)
        return self.policy.base.head(sequence[:, -1])

    def forward(self, x, enabled=True, return_reference=False):
        batch, steps, _, height, width = x.shape
        frames = x.reshape(batch * steps, 6, height, width)
        with torch.no_grad():
            encoded = self.policy.base.encoder(frames[:, :5])
            zero_aux = F.adaptive_avg_pool2d(torch.zeros_like(frames[:, 5:6]), (8, 8))
            scale, shift = self.policy.conditioner(zero_aux).chunk(2, dim=1)
            baseline = encoded * (1 + 0.1 * torch.tanh(scale)) + 0.1 * torch.tanh(shift)
        training_gradient = torch.is_grad_enabled() and self.training
        reference = None
        if return_reference or not enabled:
            with torch.no_grad():
                reference = self._actions(baseline, batch, steps, training_gradient)
        if not enabled:
            return (reference, reference) if return_reference else reference
        aux = F.adaptive_avg_pool2d(frames[:, 5:6], (8, 8))
        delta = self.residual(aux) - self.residual(torch.zeros_like(aux))
        scale, shift = delta.chunk(2, dim=1)
        corrected = baseline * (1 + self.amplitude * torch.tanh(scale)) + self.amplitude * torch.tanh(shift)
        prediction = self._actions(corrected, batch, steps, training_gradient)
        return (prediction, reference) if return_reference else prediction

def make_model(method):
    from .features import METHODS
    if method not in METHODS:
        raise ValueError("Unknown method: " + method)
    backbone = SimpleNamespace(BCRNN=BCRNN)
    return RResidualBCRNN(backbone) if method == "film_r_residual" else ModulatedBCRNN(backbone)

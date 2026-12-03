"""A practical 2-D CNO-inspired model and NLT transfer adaptation.

This simplified encoder-decoder uses filtered nonlinearities and explicit
resolution changes. It does not reproduce the original convolutional neural
operator architecture or guarantee alias-free or resolution-invariant behavior.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


class _ChannelAffineWeight(nn.Module):
    """Learnable output-channel affine transform of a convolution kernel."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        shape = (weight.shape[0],) + (1,) * (weight.ndim - 1)
        self.factor = nn.Parameter(torch.ones(shape, device=weight.device, dtype=weight.dtype))
        self.bias = nn.Parameter(torch.zeros(shape, device=weight.device, dtype=weight.dtype))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return self.factor * weight + self.bias


def apply_nlt(model: nn.Module) -> nn.Module:
    """Adapt Conv2d kernels in-place with identity-initialized channel-affine NLT.

    All existing parameters, including convolution biases, are frozen. Each
    convolution's output-channel factor and kernel offset remain trainable.
    Construct the optimizer after applying NLT. To restore a checkpoint, first
    apply NLT to the same model architecture, then load its state dict.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    convolutions = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    if not convolutions:
        raise ValueError("NLT requires at least one Conv2d")
    if any(parametrize.is_parametrized(module, "weight") for module in convolutions):
        raise ValueError("NLT cannot be applied to an already parametrized convolution")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in convolutions:
        parametrize.register_parametrization(module, "weight", _ChannelAffineWeight(module.weight))
    return model


class FilteredActivation2d(nn.Module):
    """Apply an activation on an oversampled grid, then low-pass/downsample.

    ``padding_mode='circular'`` wraps the fixed low-pass filter periodically.
    Bilinear oversampling and area downsampling remain unchanged.
    """

    def __init__(self, channels: int, activation: nn.Module | None = None,
                 padding_mode: str = "zeros"):
        super().__init__()
        if padding_mode not in ("zeros", "circular"):
            raise ValueError("padding_mode must be 'zeros' or 'circular'")
        self.padding_mode = padding_mode
        self.activation = activation if activation is not None else nn.GELU()
        # Fixed separable [1, 2, 1] low-pass filter, depthwise and normalized.
        kernel = torch.tensor([1., 2., 1.])
        kernel = torch.outer(kernel, kernel) / 16
        self.register_buffer("kernel", kernel[None, None].repeat(channels, 1, 1, 1))
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        oversampled = F.interpolate(x, size=(2*h, 2*w), mode="bilinear", align_corners=False)
        y = self.activation(oversampled)
        if self.padding_mode == "circular":
            y = F.pad(y, (1, 1, 1, 1), mode="circular")
            y = F.conv2d(y, self.kernel.to(dtype=y.dtype), groups=self.channels)
        else:
            y = F.conv2d(y, self.kernel.to(dtype=y.dtype), padding=1, groups=self.channels)
        return F.interpolate(y, size=(h, w), mode="area")


class CNOBlock2d(nn.Module):
    """Residual convolutional block with anti-alias filtered activation."""

    def __init__(self, in_channels: int, out_channels: int, activation: nn.Module | None = None,
                 padding_mode: str = "zeros"):
        super().__init__()
        if padding_mode not in ("zeros", "circular"):
            raise ValueError("padding_mode must be 'zeros' or 'circular'")
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode=padding_mode)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, padding_mode=padding_mode)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)
        self.act1 = FilteredActivation2d(out_channels, activation, padding_mode)
        self.act2 = FilteredActivation2d(out_channels, activation, padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act1(self.conv1(x))
        return self.skip(x) + self.act2(self.conv2(y))


class CNO2d(nn.Module):
    """CNO-like 2-D encoder/decoder (not an exact CNO or alias-free model).

    NLT is optional: call :func:`apply_nlt` to freeze original parameters and
    add trainable channel-wise affine kernel transforms. For periodic data use
    ``padding_mode='circular'``. To restore an NLT checkpoint, construct the
    same architecture/options, call ``apply_nlt``, then load its state dict.
    The default zero padding retains the original parameter/state_dict layout.

    Args:
        in_channels: Input feature channels (N,C,H,W).
        out_channels: Output feature channels.
        hidden_channels: Feature width at the finest scale.
        num_layers: Number of downsampling levels; channels double per level.
        activation: Activation module (default GELU).
        filtered_activation: Enable the practical anti-alias filtered activation (default True).
        padding_mode: Convolution/filter boundary rule, ``'zeros'`` (original default) or ``'circular'``.

    Spatial dimensions must be divisible by ``2**num_layers``. The filtered
    activation oversamples, applies the nonlinearity, then low-pass filters and
    downsamples; it is distinct from Neuron Linear Transformation (NLT).
    """

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = 32,
                 num_layers: int = 3, activation: nn.Module | None = None,
                 filtered_activation: bool = True, padding_mode: str = "zeros"):
        super().__init__()
        if padding_mode not in ("zeros", "circular"):
            raise ValueError("padding_mode must be 'zeros' or 'circular'")
        if min(in_channels, out_channels, hidden_channels) < 1 or num_layers < 1:
            raise ValueError("channel counts and num_layers must be positive")
        self.num_layers = num_layers
        self.factor = 2 ** num_layers
        self.lift = nn.Conv2d(in_channels, hidden_channels, 1)
        widths = [hidden_channels * 2**i for i in range(num_layers + 1)]
        make_block = lambda a, b: (CNOBlock2d(a, b, activation, padding_mode) if filtered_activation else _PlainBlock(a, b, activation, padding_mode))
        self.down_blocks = nn.ModuleList(make_block(widths[i], widths[i+1]) for i in range(num_layers))
        self.up_blocks = nn.ModuleList(make_block(2 * widths[i+1], widths[i]) for i in reversed(range(num_layers)))
        self.bottleneck = make_block(widths[-1], widths[-1])
        self.project = nn.Conv2d(hidden_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"CNO2d expects (batch, channels, height, width), got {tuple(x.shape)}")
        h, w = x.shape[-2:]
        if h % self.factor or w % self.factor:
            raise ValueError(f"height and width must be divisible by {self.factor}")
        x = self.lift(x)
        skips = []
        for block in self.down_blocks:
            x = block(x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.bottleneck(x)
        for block, skip in zip(self.up_blocks, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return self.project(x)


class _PlainBlock(nn.Module):
    """Non-filtered alternative, provided for ablations only."""
    def __init__(self, in_channels: int, out_channels: int, activation: nn.Module | None,
                 padding_mode: str = "zeros"):
        super().__init__()
        if padding_mode not in ("zeros", "circular"):
            raise ValueError("padding_mode must be 'zeros' or 'circular'")
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode=padding_mode)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, padding_mode=padding_mode)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)
        self.activation = activation if activation is not None else nn.GELU()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.conv2(self.activation(self.conv1(x)))


# Short conventional alias.
CNO = CNO2d

import math

import pytest
import torch

from nops.fno.layers.spectral_convolution import SpectralConvolution


@pytest.mark.parametrize('shape,mode', [
    ((16,), (1,)), ((16, 16), (1, 1)), ((16, 16), (1, -1)),
    ((8, 10, 12), (1, -2, 1)), ((9, 11, 13), (-1, 2, 1)),
])
def test_unit_weights_preserve_low_frequency_cosines(shape, mode):
    grids = torch.meshgrid(*(torch.arange(n) / n for n in shape), indexing='ij')
    phase = sum(k * grid for k, grid in zip(mode, grids))
    x = torch.cos(2 * math.pi * phase)[None, None]
    layer = SpectralConvolution(1, 1, [3] * len(shape), factorization='dense', bias=False)
    with torch.no_grad():
        layer.weights_real.fill_(1)
        layer.weights_imag.zero_()
    torch.testing.assert_close(layer(x), x, atol=2e-6, rtol=2e-6)


def test_large_modes_and_small_odd_resolutions_backpropagate():
    layer = SpectralConvolution(2, 3, [12, 12], factorization='dense')
    x = torch.randn(2, 2, 5, 7, requires_grad=True)
    result = layer(x)
    assert result.shape == (2, 3, 5, 7)
    result.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(layer.weights_real.grad).all()


@pytest.mark.parametrize('factorization', ['dense', 'tucker', 'cp', 'tt'])
def test_factorizations_forward_backward(factorization):
    layer = SpectralConvolution(2, 2, [3, 3], rank=2, factorization=factorization)
    x = torch.randn(1, 2, 8, 8, requires_grad=True)
    layer(x).square().mean().backward()
    assert torch.isfinite(x.grad).all()

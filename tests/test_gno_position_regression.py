import pytest
import torch

from nops.gno.models.original import GNO, GNO2D, GNO3D


@pytest.mark.parametrize('cls,n,dim,kwargs', [
    (GNO, 8, 1, {'pos_dim': 1}),
    (GNO, 8, 2, {}),
    (GNO2D, 5, 2, {}),
    (GNO3D, 9, 3, {}),
])
def test_default_and_explicit_positions(cls, n, dim, kwargs):
    model = cls(1, 1, num_gno_layers=1, radius=2, **kwargs)
    x = torch.randn(2, 1, n)
    assert model(x).shape == (2, 1, n)
    assert model(x, torch.rand(n, dim)).shape == (2, 1, n)
    assert model(x, torch.rand(2, n, dim)).shape == (2, 1, n)
    with pytest.raises(ValueError, match='Expected positions'):
        model(x, torch.rand(n, dim + 1))

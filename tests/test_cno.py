import pytest
import torch

from nops.cno import CNO, CNO2d, CNOBlock2d, FilteredActivation2d, apply_nlt


def test_cno_shape_forward_backward():
    model = CNO2d(3, 2, hidden_channels=4, num_layers=2)
    x = torch.randn(2, 3, 32, 48, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 2, 32, 48)
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_cno_alias_and_invalid_inputs():
    assert CNO is CNO2d
    model = CNO2d(1, 1, hidden_channels=2, num_layers=2)
    with pytest.raises(ValueError, match="divisible"):
        model(torch.randn(1, 1, 15, 16))
    with pytest.raises(ValueError, match="expects"):
        model(torch.randn(1, 1, 16))


def test_filtered_activation_shape_and_filter():
    layer = FilteredActivation2d(2)
    x = torch.randn(1, 2, 9, 11, requires_grad=True)
    y = layer(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None
    assert torch.allclose(layer.kernel.sum(dim=(-1, -2)), torch.ones(2, 1))


def test_nlt_identity_gradients_freeze_and_checkpoint():
    import copy

    torch.manual_seed(2)
    model = CNO2d(1, 1, hidden_channels=2, num_layers=1, filtered_activation=False)
    x = torch.randn(1, 1, 8, 8)
    expected = model(x).detach()
    apply_nlt(model)
    assert torch.allclose(model(x), expected)
    assert all(not p.requires_grad for n, p in model.named_parameters() if ".parametrizations.weight.0." not in n)
    model(x).sum().backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(p.grad is not None for p in trainable)
    restored = copy.deepcopy(model)
    clone = CNO2d(1, 1, hidden_channels=2, num_layers=1, filtered_activation=False)
    apply_nlt(clone)
    clone.load_state_dict(model.state_dict())
    assert torch.equal(restored(x), clone(x))
    assert all(p.device == x.device for p in clone.parameters())


def test_cno_block_channel_change():
    assert CNOBlock2d(2, 4)(torch.randn(1, 2, 8, 8)).shape == (1, 4, 8, 8)


def test_circular_filtered_activation_matches_periodic_filter():
    layer = FilteredActivation2d(2, padding_mode="circular")
    x = torch.randn(1, 2, 7, 9)
    oversampled = torch.nn.functional.interpolate(x, size=(14, 18), mode="bilinear", align_corners=False)
    activated = layer.activation(oversampled)
    periodic = torch.nn.functional.conv2d(
        torch.nn.functional.pad(activated, (1, 1, 1, 1), mode="circular"),
        layer.kernel, groups=2,
    )
    expected = torch.nn.functional.interpolate(periodic, size=(7, 9), mode="area")
    torch.testing.assert_close(layer(x), expected)


def test_padding_modes_keep_state_dict_and_default_output():
    torch.manual_seed(4)
    original = CNO2d(1, 2, hidden_channels=2, num_layers=1)
    default = CNO2d(1, 2, hidden_channels=2, num_layers=1, padding_mode="zeros")
    assert original.state_dict().keys() == default.state_dict().keys()
    default.load_state_dict(original.state_dict())
    x = torch.randn(1, 1, 8, 8)
    torch.testing.assert_close(original(x), default(x), rtol=0, atol=0)
    circular = CNO2d(1, 2, hidden_channels=2, num_layers=1, padding_mode="circular")
    assert original.state_dict().keys() == circular.state_dict().keys()
    circular.load_state_dict(original.state_dict())
    circular(x).sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in circular.parameters())


@pytest.mark.parametrize("factory", [
    lambda mode: CNO2d(1, 1, hidden_channels=2, num_layers=1, padding_mode=mode),
    lambda mode: CNOBlock2d(1, 1, padding_mode=mode),
    lambda mode: FilteredActivation2d(1, padding_mode=mode),
])
def test_invalid_padding_mode(factory):
    with pytest.raises(ValueError, match="padding_mode"):
        factory("reflect")


def test_nlt_duplicate_rejected():
    model = CNO2d(1, 1, hidden_channels=2, num_layers=1, filtered_activation=False)
    apply_nlt(model)
    with pytest.raises(ValueError, match="already parametrized"):
        apply_nlt(model)


def test_circular_cpu_and_available_gpu():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for device in devices:
        model = CNO2d(1, 1, hidden_channels=2, num_layers=1, padding_mode="circular").to(device)
        x = torch.randn(1, 1, 8, 8, device=device, requires_grad=True)
        model(x).sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

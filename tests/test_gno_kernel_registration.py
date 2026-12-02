import io

import torch

from nops.gno.layers.integral_transform import IntegralTransform


def test_optimizer_before_forward_updates_lazy_kernel_and_checkpoint_loads():
    torch.manual_seed(42)
    layer = IntegralTransform(1, 1, 4)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    x = torch.tensor([[[1.0], [2.0]]])
    pos = torch.tensor([[[0.0, 0.0], [1.0, 0.5]]])
    edges = torch.tensor([[0, 1], [1, 0]])
    loss = layer(x, pos, edges).square().sum()
    before = layer.first_layer.weight.detach().clone()
    loss.backward()
    assert layer.first_layer.weight.grad is not None
    optimizer.step()
    assert not torch.equal(before, layer.first_layer.weight)

    buffer = io.BytesIO()
    torch.save(layer.state_dict(), buffer)
    buffer.seek(0)
    restored = IntegralTransform(1, 1, 4)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    torch.testing.assert_close(layer(x, pos, edges), restored(x, pos, edges))


def test_lazy_layer_respects_model_dtype():
    layer = IntegralTransform(1, 1, 4).double()
    layer(torch.ones(1, 2, 1, dtype=torch.float64),
          torch.zeros(1, 2, 3, dtype=torch.float64), torch.tensor([[0], [1]]))
    assert layer.first_layer.weight.dtype == torch.float64

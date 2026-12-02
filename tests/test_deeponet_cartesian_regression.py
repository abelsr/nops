import torch

from nops.deeponet.models import DeepONet, DeepONetCartesianProd


def test_cartesian_multioutput_matches_base_and_backpropagates():
    torch.manual_seed(1)
    cartesian = DeepONetCartesianProd([3, 4], [2, 4], num_outputs=2)
    reference = DeepONet([3, 4], [2, 4], num_outputs=2)
    reference.load_state_dict(cartesian.state_dict())
    branch = torch.randn(2, 3, requires_grad=True)
    trunk = torch.randn(2, 3, 2, requires_grad=True)

    actual = cartesian(branch, trunk.reshape(-1, 2))
    expected = reference(branch, trunk)
    assert actual.shape == (2, 3, 2)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert branch.grad is not None and trunk.grad is not None
    assert cartesian.output_transform.weight.grad is not None

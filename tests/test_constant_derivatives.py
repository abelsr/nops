import pytest
import torch

from nops.losses.derivatives import gradient, laplacian, second_time_derivative, time_derivative, vector_laplacian


def test_linear_and_constant_spatial_fields():
    x = torch.randn(4, 2, requires_grad=True)
    for u in (x[:, 0], torch.ones(4), torch.ones(4, requires_grad=True)):
        torch.testing.assert_close(laplacian(u, x), torch.zeros(4))
    torch.testing.assert_close(vector_laplacian(torch.stack((x[:, 0], x[:, 1]), -1), x), torch.zeros(4, 2))
    with pytest.raises(ValueError):
        gradient(torch.ones(4), torch.randn(4, 2))


def test_zero_laplacian_can_backpropagate_and_quadratic_parameters_train():
    x = torch.randn(4, 2, requires_grad=True)
    a = torch.nn.Parameter(torch.tensor(2.0))
    lap = laplacian(a * x[:, 0] ** 2 + x[:, 1], x)
    torch.testing.assert_close(lap, torch.full((4,), 4.0))
    lap.mean().backward()
    torch.testing.assert_close(a.grad, torch.tensor(2.0))
    laplacian(x[:, 0], x).sum().backward()


def test_linear_and_independent_time_derivatives():
    t = torch.rand(4, 1, requires_grad=True)
    torch.testing.assert_close(second_time_derivative(t[:, 0], t), torch.zeros(4))
    torch.testing.assert_close(time_derivative(torch.ones(4), t), torch.zeros(4))
    torch.testing.assert_close(second_time_derivative(t[:, 0] ** 2, t), torch.full((4,), 2.0))

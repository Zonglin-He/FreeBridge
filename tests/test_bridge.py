import math

import pytest
import torch

from freebridge.bridge import Drift, Objective, integrate, nearest_sq


def test_selected_distance_gradient_across_chunks():
    z = torch.tensor([[1.0, 2.0], [4.0, 0.0]], requires_grad=True)
    bank = torch.tensor([[0.0, 0.0], [1.0, 3.0], [5.0, 0.0]], requires_grad=True)
    d = nearest_sq(z, bank, chunk=1)
    torch.testing.assert_close(d, torch.ones(2))
    d.sum().backward()
    torch.testing.assert_close(z.grad, torch.tensor([[0.0, -2.0], [-2.0, 0.0]]))
    assert bank.grad is None


def test_equation_11_drift_and_noise_scaling():
    x = torch.zeros(3, 2)
    eps = torch.ones(4, 3, 2)
    result = integrate(
        lambda z, t, c: 2 * torch.ones_like(z), x, None, 4, 0.5, noise=eps
    )
    torch.testing.assert_close(result, x + 3.0)
    with pytest.raises(ValueError):
        integrate(None, x, None, 4, 0)


def test_brownian_terminal_variance():
    x = torch.zeros(20000, 1)
    result = integrate(
        lambda z, t, c: torch.zeros_like(z),
        x,
        None,
        20,
        0.3,
        generator=torch.Generator().manual_seed(120),
    )
    assert abs(result.var().item() - 0.09) < 0.003


def test_equation_12_left_endpoint_quadrature_and_gradient():
    speed = torch.tensor(2.0, requires_grad=True)
    x = torch.zeros(2, 1)
    y = x + 4
    terms = Objective(steps=2, sigma=0.5, bank_weight=0.3)(
        lambda z, t, c: speed.expand_as(z),
        x,
        y,
        torch.zeros(2),
        noise=torch.zeros(2, 2, 1),
    )
    # States 0,1,2 give control 8 and left-point support (0+1)/2.
    assert terms["support"].item() == 0.5
    assert terms["control"].item() == 8
    assert math.isclose(terms["loss"].item(), 12.15, abs_tol=1e-6)
    terms["loss"].backward()
    assert speed.grad.item() == pytest.approx(8 + 0.15 - 4)


def test_no_pairing_is_permutation_invariant():
    x = torch.tensor([[0.0], [2.0], [6.0]])
    c = torch.zeros(3)

    def cost(mode, y):
        return Objective(steps=1, endpoint=mode, bank_weight=0)(
            lambda z, t, c: z * 0, x, y, c, noise=torch.zeros_like(x)[None]
        )["endpoint"]

    assert cost("paired", x.flip(0)) > cost("paired", x)
    torch.testing.assert_close(cost("energy", x.flip(0)), cost("energy", x))


def test_time_and_condition_reach_all_layers():
    torch.manual_seed(10)
    model = Drift(7, 2, width=16)
    z = torch.ones(2, 7)
    c = torch.tensor([0, 1])
    a = model(z, 0.25, c)
    assert not torch.equal(a[0], a[1])
    assert not torch.equal(a, model(z, 0.75, c))
    a.sum().backward()
    assert len([m for m in model.modules() if isinstance(m, torch.nn.Linear)]) == 6
    assert all(p.grad.abs().sum() > 0 for p in model.parameters())

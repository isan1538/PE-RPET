import torch

from rpet.utils import ns_residuals_direct


def test_navier_stokes_residual_shapes_are_finite():
    xyt = torch.randn(1, 8, 3, requires_grad=True)
    x, y, t = xyt[..., 0:1], xyt[..., 1:2], xyt[..., 2:3]
    u = x.square() + t
    v = y.square() - t
    p = x + y
    uvp = torch.cat([u, v, p], dim=-1)

    r_u, r_v, r_c = ns_residuals_direct(uvp, xyt, nu=0.01)
    assert r_u.shape == (1, 8, 1)
    assert r_v.shape == (1, 8, 1)
    assert r_c.shape == (1, 8, 1)
    assert torch.isfinite(r_u).all()
    assert torch.isfinite(r_v).all()
    assert torch.isfinite(r_c).all()

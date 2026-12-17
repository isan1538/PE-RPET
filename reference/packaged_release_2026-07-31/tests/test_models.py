import torch

from rpet import PINNConfig, PINNModelNS, RPETConfig, RPETModelNS


def test_pinn_forward_shape():
    model = PINNModelNS(PINNConfig(width=16, depth=2))
    xyt = torch.randn(7, 3)
    assert model(xyt).shape == (7, 3)


def test_rpet_pure_forward_shape_and_finiteness():
    cfg = RPETConfig(
        d_patch=2,
        d_pos=3,
        n_embd=32,
        n_head=4,
        n_layer=1,
        dropout=0.0,
        residual_hidden=16,
        use_known_physics_bias=False,
        use_residual_attention=False,
    )
    model = RPETModelNS(cfg, out_dim=3, mode="pure").eval()
    context_features = torch.randn(1, 6, 2)
    context_positions = torch.randn(1, 6, 3)
    query_positions = torch.randn(1, 4, 3)
    with torch.no_grad():
        output = model(context_features, context_positions, query_positions)
    assert output.shape == (1, 4, 3)
    assert torch.isfinite(output).all()

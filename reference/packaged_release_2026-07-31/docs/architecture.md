# Architecture

## Inputs and outputs

For the cylinder-wake problem, RPET receives sparse context observations and query points:

- Context features: velocity `(u, v)` with shape `(B, P, 2)`.
- Context positions: `(x, y, t)` with shape `(B, P, 3)`.
- Query positions: `(x, y, t)` with shape `(B, Q, 3)`.
- Predictions: `(u, v, p)` with shape `(B, Q, 3)`.

## Encoder

Context velocity and position values are independently projected into the Transformer
embedding dimension. A learned global token is prepended before a stack of PET blocks.

The attention logits can receive two additive biases:

1. A known diffusion-kernel bias based on spatial distance and positive time difference.
2. In residual mode, a learned pairwise correction produced from context features and positions.

The known bias is controlled by `alpha`; the residual bias is controlled by
`beta_residual_attn` and clipped for numerical stability.

## Query decoder

Query coordinates are embedded by an MLP, cross-attended to the encoded context, and passed
to a FiLM-modulated SIREN decoder. The decoder predicts velocity and pressure continuously at
arbitrary query coordinates.

## Physics losses

Automatic differentiation computes the incompressible Navier–Stokes momentum and continuity
residuals. In residual mode, a learned missing-physics network predicts corrections to the two
momentum equations. A regularization term limits the correction from replacing all known physics.

## Controlled modes

| Mode | Known physics bias | Learned attention correction | Missing-PDE correction |
|---|---|---|---|
| `pure` | No | No | No |
| `physics` | Yes | No | No |
| `residual` | Yes | Yes | Yes |

## Diagrams

![RPET reconstruction backbone](assets/rpet_reconstruction_backbone.svg)

![Residual physics training signal](assets/rpet_physics_residual_training_signal.svg)

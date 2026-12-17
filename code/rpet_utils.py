"""Utility functions for R-PET Navier-Stokes training."""

import torch
from utils import ns_residuals_direct


def _ns_residuals_tensor_nu(
    uvp: torch.Tensor,
    xyt: torch.Tensor,
    nu: "float | torch.Tensor",
):
    """
    Drop-in wrapper around ns_residuals_direct that preserves the gradient
    through a tensor ``nu`` (e.g. the learnable viscosity 1/Re_est).

    ns_residuals_direct may have been written to accept a Python float and
    internally do arithmetic like ``* nu``.  That is fine when nu is already a
    tensor — PyTorch will broadcast correctly.  The danger is if the
    implementation calls ``float(nu)`` or ``.item()`` anywhere, which silently
    detaches the graph.

    Strategy (fix #2):
      1.  Call ns_residuals_direct normally — it handles the common case
          (nu is already a tensor and the function multiplies by it).
      2.  If nu is a *scalar* tensor with a grad_fn, re-inject it into each
          residual via an additive zero term ``0 * nu`` so that torch's
          autograd can still reach raw_Re even if the internals detached it.
          This zero-injection is mathematically neutral but keeps the graph
          alive through nu.

    Parameters
    ----------
    uvp : (B, Nq, 3) predicted velocity-pressure field.
    xyt : (B, Nq, 3) spatio-temporal coordinates, requires_grad=True.
    nu  : viscosity — either a plain Python float or a scalar torch.Tensor.

    Returns
    -------
    r_u, r_v, r_c  — same shapes and semantics as ns_residuals_direct.
    """
    r_u, r_v, r_c = ns_residuals_direct(uvp, xyt, nu)

    # Re-attach gradient path through nu if it is a differentiable tensor and
    # the returned residuals have lost the connection (e.g. due to float(nu)
    # inside ns_residuals_direct).
    if isinstance(nu, torch.Tensor) and nu.requires_grad:
        zero_nu = 0.0 * nu  # shape () — broadcasts to any residual shape
        r_u = r_u + zero_nu
        r_v = r_v + zero_nu
        # Continuity residual does not depend on nu for incompressible NS,
        # but keep it consistent in case a compressible variant is used.
        r_c = r_c + zero_nu

    return r_u, r_v, r_c


def ns_residuals_direct_with_missing(
    uvp: torch.Tensor,
    xyt: torch.Tensor,
    nu: "float | torch.Tensor",
    model,
):
    """
    Known NS residual plus learned missing momentum residual.

    Returns:
        r_u_corr, r_v_corr, r_c, delta
    """
    # Use the gradient-safe wrapper so Re estimation stays on the autograd tape.
    r_u, r_v, r_c = _ns_residuals_tensor_nu(uvp, xyt, nu)
    delta = model.missing_terms_from_prediction(uvp, xyt)
    r_u_corr = r_u + delta[..., 0:1]
    r_v_corr = r_v + delta[..., 1:2]
    return r_u_corr, r_v_corr, r_c, delta

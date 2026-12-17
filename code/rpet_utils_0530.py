"""Utility functions for R-PET Navier-Stokes training."""

import torch
from utils import ns_residuals_direct


def ns_residuals_direct_with_missing(uvp: torch.Tensor, xyt: torch.Tensor, nu: float, model):
    """
    Known NS residual plus learned missing momentum residual.

    Returns:
        r_u_corr, r_v_corr, r_c, delta
    """
    r_u, r_v, r_c = ns_residuals_direct(uvp, xyt, nu)
    delta = model.missing_terms_from_prediction(uvp, xyt)
    r_u_corr = r_u + delta[..., 0:1]
    r_v_corr = r_v + delta[..., 1:2]
    return r_u_corr, r_v_corr, r_c, delta
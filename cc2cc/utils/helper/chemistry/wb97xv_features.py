"""Analytical 4-channel semilocal wB97X-V energy-density features and derivatives.

Matches Libxc ``HYB_GGA_XC_WB97X_V`` (ID 466) exactly in float64 on NumPy or CuPy:
- Channel 0: short-range LSDA exchange (``_cx0`` term at ``omega = 0.3``).
- Channel 1: short-range B97 GGA inhomogeneous exchange (``_cx1, _cx2`` terms).
- Channel 2: opposite-spin B97 correlation (Stoll PW92 with ``_cos0, _cos1``).
- Channel 3: same-spin B97 correlation (PW92 with ``_css0, _css1``).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erf as _scipy_erf

SUPPORTED_BASELINES = ("b3lyp", "wb97x_v")

_OMEGA = 0.3
_CX0 = 0.833
_CX1 = 0.603
_CX2 = 1.194
_CSS0 = 0.556
_CSS1 = -0.257
_COS0 = 1.219
_COS1 = -1.85

_GAMMA_X = 0.004
_GAMMA_CSS = 0.2
_GAMMA_COS = 0.006

# Libxc HYB_GGA_XC_WB97X_V uses the original 1992 PW92 rounded parameters.
_PW_UNPOL = (0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
_PW_POL = (0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
_PW_ALPHA = (0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
_PW_FPP0 = 1.709921
_F_DENOM = 2.0 ** (4.0 / 3.0) - 2.0

_CX_LDA = -1.5 * (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
_KF_FACTOR = (6.0 * math.pi**2) ** (1.0 / 3.0)
_RS_FACTOR = (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
_SQRT_PI = math.sqrt(math.pi)

# Match Libxc default GGA density screening for per-spin and total channels.
_DENS_THRESH = 1e-14


def normalize_baseline_name(baseline: str) -> str:
    """Normalize supported baseline aliases to canonical module names."""
    key = baseline.strip().lower()
    if key in ("", "b3lyp"):
        return "b3lyp"
    if key in ("wb97x_v", "wb97x-v"):
        return "wb97x_v"
    raise ValueError(f"Unsupported baseline: {baseline}")


def _array_backend(array):
    if type(array).__module__.startswith("cupy"):
        import cupy as cp
        from cupyx.scipy.special import erf as cupy_erf

        return cp, cupy_erf
    return np, _scipy_erf


def _pw92_g_and_deriv(xp, rs, params):
    """Evaluate PW92 auxiliary function G(rs) and dG/drs."""
    a_val, alpha1, beta1, beta2, beta3, beta4 = params
    rs_half = xp.sqrt(rs)
    rs_32 = rs * rs_half
    rs_2 = rs * rs
    q0 = -2.0 * a_val * (1.0 + alpha1 * rs)
    dq0 = -2.0 * a_val * alpha1
    q1 = 2.0 * a_val * (beta1 * rs_half + beta2 * rs + beta3 * rs_32 + beta4 * rs_2)
    dq1 = a_val * (beta1 / rs_half + 2.0 * beta2 + 3.0 * beta3 * rs_half + 4.0 * beta4 * rs)
    inv_q1 = 1.0 / q1
    log_term = xp.log1p(inv_q1)
    g = q0 * log_term
    dg = dq0 * log_term - q0 * dq1 * inv_q1 / (q1 + 1.0)
    return g, dg


def _pw92_energy_and_deriv_pol(xp, r_s):
    """Evaluate spin-polarized PW92 energy density e_c(r_s, 0) and de_c/dr_s."""
    mask = r_s > _DENS_THRESH
    safe_r = xp.where(mask, r_s, 1.0)
    rs = _RS_FACTOR * safe_r ** (-1.0 / 3.0)
    ec1, dec1_drs = _pw92_g_and_deriv(xp, rs, _PW_POL)
    e = xp.where(mask, safe_r * ec1, 0.0)
    de = xp.where(mask, ec1 - (rs / 3.0) * dec1_drs, 0.0)
    return e, de


def _pw92_energy_and_deriv_total(xp, ra, rb):
    """Evaluate PW92 energy density e_c(ra, rb) and (de_c/dra, de_c/drb)."""
    rt = ra + rb
    mask = rt > _DENS_THRESH
    safe_rt = xp.where(mask, rt, 1.0)
    zeta = xp.clip((ra - rb) / safe_rt, -1.0, 1.0)
    rs = _RS_FACTOR * safe_rt ** (-1.0 / 3.0)

    ec0, dec0_drs = _pw92_g_and_deriv(xp, rs, _PW_UNPOL)
    ec1, dec1_drs = _pw92_g_and_deriv(xp, rs, _PW_POL)
    ac_neg, dac_neg_drs = _pw92_g_and_deriv(xp, rs, _PW_ALPHA)
    ac = -ac_neg
    dac_drs = -dac_neg_drs

    one_p_z = xp.maximum(1.0 + zeta, 0.0)
    one_m_z = xp.maximum(1.0 - zeta, 0.0)
    f = (one_p_z ** (4.0 / 3.0) + one_m_z ** (4.0 / 3.0) - 2.0) / _F_DENOM
    df_dz = (4.0 / 3.0) * (one_p_z ** (1.0 / 3.0) - one_m_z ** (1.0 / 3.0)) / _F_DENOM

    z3 = zeta * zeta * zeta
    z4 = z3 * zeta
    f_over_fpp0 = f / _PW_FPP0
    eps = ec0 + ac * f_over_fpp0 * (1.0 - z4) + (ec1 - ec0) * f * z4
    deps_drs = (
        dec0_drs
        + dac_drs * f_over_fpp0 * (1.0 - z4)
        + (dec1_drs - dec0_drs) * f * z4
    )
    deps_dz = (
        ac * (df_dz * (1.0 - z4) - 4.0 * f * z3) / _PW_FPP0
        + (ec1 - ec0) * (df_dz * z4 + 4.0 * f * z3)
    )

    de_drt = eps - (rs / 3.0) * deps_drs
    dea = de_drt + (1.0 - zeta) * deps_dz
    deb = de_drt - (1.0 + zeta) * deps_dz

    e = xp.where(mask, safe_rt * eps, 0.0)
    dea = xp.where(mask, dea, 0.0)
    deb = xp.where(mask, deb, 0.0)
    return e, dea, deb


def _sr_exchange_factor_and_deriv(xp, erf_fn, a):
    """Evaluate erf short-range attenuation factor F(a) and dF/da for a = omega / (2 k_F)."""
    # Use asymptotic series for large a to avoid cancellation in (2a - 4a^3) exp(-1/(4a^2)) - 3a + 4a^3.
    large = a > 1.0
    a_s = xp.where(large, 0.5, a)
    a_l = xp.where(large, a, 2.0)

    a_s2 = a_s * a_s
    a_s3 = a_s2 * a_s
    inv_2as = 0.5 / a_s
    exp_s = xp.exp(-inv_2as * inv_2as)
    erf_s = erf_fn(inv_2as)
    bracket_s = _SQRT_PI * erf_s + (2.0 * a_s - 4.0 * a_s3) * exp_s - 3.0 * a_s + 4.0 * a_s3
    f_s = 1.0 - (8.0 / 3.0) * a_s * bracket_s
    # The 1/a terms from d(erf)/da and d(exp)/da cancel identically.
    df_s = -(8.0 / 3.0) * (
        _SQRT_PI * erf_s + (2.0 * a_s - 16.0 * a_s3) * exp_s - 6.0 * a_s + 16.0 * a_s3
    )

    # Expanding erf(z) and exp(-z^2) in y = z^2 = 1/(4a^2) gives F(a) = sum_{n>=2} (-1)^n 2 y^(n-1) / ((n+1)!(2n-1)).
    y = 0.25 / (a_l * a_l)
    f_l = xp.zeros_like(a_l)
    df_l = xp.zeros_like(a_l)
    y_pow = y
    fact = 2.0
    for n in range(2, 18):
        fact *= n + 1
        sign = 1.0 if n % 2 == 0 else -1.0
        coeff = sign * 2.0 / (fact * (2 * n - 1))
        f_l = f_l + coeff * y_pow
        df_l = df_l - 2.0 * (n - 1) * coeff * y_pow / a_l
        y_pow = y_pow * y

    return xp.where(large, f_l, f_s), xp.where(large, df_l, df_s)


def _eval_spin_exchange(xp, erf_fn, rho_s, sigma_ss):
    """Evaluate per-spin SR-LSDA (ch 0) and SR-B97 GGA (ch 1) exchange and derivatives."""
    mask = rho_s > _DENS_THRESH
    safe_r = xp.where(mask, rho_s, 1.0)
    safe_s = xp.where(mask, xp.maximum(sigma_ss, 0.0), 0.0)

    r13 = safe_r ** (1.0 / 3.0)
    r43 = safe_r * r13
    r83 = r43 * r43
    ex_lda = _CX_LDA * r43
    dex_lda_dr = (4.0 / 3.0) * _CX_LDA * r13

    kf = _KF_FACTOR * r13
    a = _OMEGA / (2.0 * kf)
    da_dr = -a / (3.0 * safe_r)

    f_sr, df_sr_da = _sr_exchange_factor_and_deriv(xp, erf_fn, a)
    ex_sr = ex_lda * f_sr
    dex_sr_dr = dex_lda_dr * f_sr + ex_lda * df_sr_da * da_dr

    e0 = xp.where(mask, _CX0 * ex_sr, 0.0)
    de0_dr = xp.where(mask, _CX0 * dex_sr_dr, 0.0)

    x2 = safe_s / r83
    gx_arg = _GAMMA_X * x2
    inv_denom = 1.0 / (1.0 + gx_arg)
    u = gx_arg * inv_denom
    g_gga = _CX1 * u + _CX2 * u * u
    dg_du = _CX1 + 2.0 * _CX2 * u
    du_dx2 = _GAMMA_X * inv_denom * inv_denom
    dg_dx2 = dg_du * du_dx2

    e1 = xp.where(mask, ex_sr * g_gga, 0.0)
    de1_dr = xp.where(
        mask,
        dex_sr_dr * g_gga + ex_sr * dg_dx2 * (-(8.0 / 3.0) * x2 / safe_r),
        0.0,
    )
    de1_ds = xp.where(mask, ex_sr * dg_dx2 / r83, 0.0)
    return e0, de0_dr, e1, de1_dr, de1_ds


def _eval_spin_correlation_ss(xp, rho_s, sigma_ss):
    """Evaluate single-spin contribution to B97 same-spin correlation (ch 3)."""
    mask = rho_s > _DENS_THRESH
    safe_r = xp.where(mask, rho_s, 1.0)
    safe_s = xp.where(mask, xp.maximum(sigma_ss, 0.0), 0.0)
    r43 = safe_r ** (4.0 / 3.0)
    r83 = r43 * r43

    ec_s, dec_s_dr = _pw92_energy_and_deriv_pol(xp, rho_s)
    x2 = safe_s / r83
    arg = _GAMMA_CSS * x2
    inv_denom = 1.0 / (1.0 + arg)
    u = arg * inv_denom
    g = _CSS0 + _CSS1 * u
    dg_dx2 = _CSS1 * _GAMMA_CSS * inv_denom * inv_denom

    e = xp.where(mask, ec_s * g, 0.0)
    de_dr = xp.where(
        mask,
        dec_s_dr * g + ec_s * dg_dx2 * (-(8.0 / 3.0) * x2 / safe_r),
        0.0,
    )
    de_ds = xp.where(mask, ec_s * dg_dx2 / r83, 0.0)
    return e, de_dr, de_ds


def eval_wb97xv_cube_components(rho, *, unrestricted: bool):
    """Return 4-channel semilocal wB97X-V energy densities and gradient derivatives.

    For ``unrestricted=False``, ``rho`` has shape ``(4, N)`` and outputs have
    shapes ``(4, N)`` and ``(4, 4, N)`` with derivatives wrt ``(rho, gx, gy, gz)``.
    For ``unrestricted=True``, ``rho`` is a 2-tuple or ``(2, 4, N)`` array and
    outputs have shapes ``(4, N)`` and ``(4, 2, 4, N)`` with per-spin derivatives.
    """
    if unrestricted:
        rho_a, rho_b = rho[0], rho[1]
        xp, erf_fn = _array_backend(rho_a)
        ra = xp.asarray(rho_a[0], dtype=xp.float64)
        rb = xp.asarray(rho_b[0], dtype=xp.float64)
        ga = xp.asarray(rho_a[1:4], dtype=xp.float64)
        gb = xp.asarray(rho_b[1:4], dtype=xp.float64)
    else:
        xp, erf_fn = _array_backend(rho)
        rt_in = xp.asarray(rho[0], dtype=xp.float64)
        gt_in = xp.asarray(rho[1:4], dtype=xp.float64)
        ra = 0.5 * rt_in
        rb = ra
        ga = 0.5 * gt_in
        gb = ga

    sa = xp.sum(ga * ga, axis=0)
    sb = xp.sum(gb * gb, axis=0)
    ngrid = ra.shape[0]

    # Exchange channels (0: SR-LSDA, 1: SR-B97 GGA).
    e0a, de0_dra, e1a, de1_dra, de1_dsa = _eval_spin_exchange(xp, erf_fn, ra, sa)
    e0b, de0_drb, e1b, de1_drb, de1_dsb = _eval_spin_exchange(xp, erf_fn, rb, sb)
    e0 = e0a + e0b
    e1 = e1a + e1b

    # Same-spin correlation channel (3).
    e3a, de3_dra, de3_dsa = _eval_spin_correlation_ss(xp, ra, sa)
    e3b, de3_drb, de3_dsb = _eval_spin_correlation_ss(xp, rb, sb)
    e3 = e3a + e3b

    # Opposite-spin correlation channel (2): Stoll decomposition of PW92.
    ec_tot, dec_tot_dra, dec_tot_drb = _pw92_energy_and_deriv_total(xp, ra, rb)
    ec_a0, dec_a0_dra = _pw92_energy_and_deriv_pol(xp, ra)
    ec_0b, dec_0b_drb = _pw92_energy_and_deriv_pol(xp, rb)
    ec_os = ec_tot - ec_a0 - ec_0b
    dec_os_dra = dec_tot_dra - dec_a0_dra
    dec_os_drb = dec_tot_drb - dec_0b_drb

    mask_a = ra > _DENS_THRESH
    mask_b = rb > _DENS_THRESH
    safe_ra = xp.where(mask_a, ra, 1.0)
    safe_rb = xp.where(mask_b, rb, 1.0)
    r83_a = safe_ra ** (8.0 / 3.0)
    r83_b = safe_rb ** (8.0 / 3.0)
    xa2 = xp.where(mask_a, xp.maximum(sa, 0.0) / r83_a, 0.0)
    xb2 = xp.where(mask_b, xp.maximum(sb, 0.0) / r83_b, 0.0)
    x_avg2 = 0.5 * (xa2 + xb2)

    arg_os = _GAMMA_COS * x_avg2
    inv_os = 1.0 / (1.0 + arg_os)
    u_os = arg_os * inv_os
    g_os = _COS0 + _COS1 * u_os
    dg_os_dxavg2 = _COS1 * _GAMMA_COS * inv_os * inv_os

    mask_os = (ra + rb) > _DENS_THRESH
    e2 = xp.where(mask_os, ec_os * g_os, 0.0)
    dxa2_dra = xp.where(mask_a, -(8.0 / 3.0) * xa2 / safe_ra, 0.0)
    dxb2_drb = xp.where(mask_b, -(8.0 / 3.0) * xb2 / safe_rb, 0.0)
    dxa2_dsa = xp.where(mask_a, 1.0 / r83_a, 0.0)
    dxb2_dsb = xp.where(mask_b, 1.0 / r83_b, 0.0)

    de2_dra = xp.where(
        mask_os, dec_os_dra * g_os + ec_os * dg_os_dxavg2 * 0.5 * dxa2_dra, 0.0
    )
    de2_drb = xp.where(
        mask_os, dec_os_drb * g_os + ec_os * dg_os_dxavg2 * 0.5 * dxb2_drb, 0.0
    )
    de2_dsa = xp.where(mask_os, ec_os * dg_os_dxavg2 * 0.5 * dxa2_dsa, 0.0)
    de2_dsb = xp.where(mask_os, ec_os * dg_os_dxavg2 * 0.5 * dxb2_dsb, 0.0)

    input_mat = xp.stack((e0, e1, e2, e3), axis=0)
    if unrestricted:
        vxc_mat = xp.zeros((4, 2, 4, ngrid), dtype=xp.float64)
        vxc_mat[0, 0, 0] = de0_dra
        vxc_mat[0, 1, 0] = de0_drb
        vxc_mat[1, 0, 0] = de1_dra
        vxc_mat[1, 1, 0] = de1_drb
        vxc_mat[1, 0, 1:4] = (2.0 * de1_dsa)[None, :] * ga
        vxc_mat[1, 1, 1:4] = (2.0 * de1_dsb)[None, :] * gb
        vxc_mat[2, 0, 0] = de2_dra
        vxc_mat[2, 1, 0] = de2_drb
        vxc_mat[2, 0, 1:4] = (2.0 * de2_dsa)[None, :] * ga
        vxc_mat[2, 1, 1:4] = (2.0 * de2_dsb)[None, :] * gb
        vxc_mat[3, 0, 0] = de3_dra
        vxc_mat[3, 1, 0] = de3_drb
        vxc_mat[3, 0, 1:4] = (2.0 * de3_dsa)[None, :] * ga
        vxc_mat[3, 1, 1:4] = (2.0 * de3_dsb)[None, :] * gb
    else:
        # For RKS, rho_a = rho_b = 0.5 * rho and grad_a = grad_b = 0.5 * grad.
        # Therefore de/drho_tot = 0.5 * (de/dra + de/drb) and
        # de/d(grad_tot) = 0.5 * (2 * de/dsa * ga + 2 * de/dsb * gb) = (de/dsa) * (0.5 * grad_tot).
        vxc_mat = xp.zeros((4, 4, ngrid), dtype=xp.float64)
        vxc_mat[0, 0] = 0.5 * (de0_dra + de0_drb)
        vxc_mat[1, 0] = 0.5 * (de1_dra + de1_drb)
        vxc_mat[1, 1:4] = (2.0 * de1_dsa)[None, :] * ga
        vxc_mat[2, 0] = 0.5 * (de2_dra + de2_drb)
        vxc_mat[2, 1:4] = (2.0 * de2_dsa)[None, :] * ga
        vxc_mat[3, 0] = 0.5 * (de3_dra + de3_drb)
        vxc_mat[3, 1:4] = (2.0 * de3_dsa)[None, :] * ga
    return input_mat, vxc_mat


__all__ = [
    "SUPPORTED_BASELINES",
    "eval_wb97xv_cube_components",
    "normalize_baseline_name",
]

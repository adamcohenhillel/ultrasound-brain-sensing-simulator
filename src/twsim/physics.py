"""Acoustic and receiver parameters for the 2 MHz array model."""

import math

import numpy as np


def element_centers_m():
    """Positions in (y, z) order, with element index 16*y + z."""
    axis = (np.arange(16, dtype=np.float64) - 7.5) * 2.25e-3
    y, z = np.meshgrid(axis, axis, indexing="ij")
    return np.stack([y.ravel(), z.ravel()], axis=1)


def noise_rms_pa(area_m2, bandwidth_hz):
    """Pressure-equivalent noise with 10 dB insertion loss and 4 dB amplifier figure."""
    spectral_density = math.sqrt(1.380649e-23 * 310.15 * 1.48e6 * 10**1.4 / area_m2)
    return spectral_density * math.sqrt(bandwidth_hz)


# RBC physical constants (Shung et al. 1976; Cobbold 2007 Ch. 7)
RBC_VOLUME_M3 = 87.0e-18  # 87 um^3
KAPPA_RBC = 34.1e-11  # Pa^-1
KAPPA_PLASMA = 40.9e-11  # Pa^-1
RHO_RBC = 1092.0  # kg/m^3
RHO_PLASMA = 1021.0  # kg/m^3
C_BLOOD = 1570.0  # m/s


# Brain parenchyma backscatter benchmark (Cobbold 2007: ~1e-3 cm^-1 sr^-1 at 5 MHz, ~f^2.5)
BRAIN_BSC_5MHZ_CM_SR = 1.0e-3
BRAIN_BSC_EXP = 2.5


def percus_yevick_w(hct: float) -> float:
    """3D Percus-Yevick hard-sphere packing factor W(H) = (1 - H)^4 / (1 + 2H)^2."""
    return ((1.0 - hct) ** 4) / ((1.0 + 2.0 * hct) ** 2)


def rbc_bsc(f0_hz: float, hct: float = 0.45, s_agg: float = 1.0) -> float:
    """Whole-blood volumetric backscatter coefficient eta(f, H) in m^-1 sr^-1."""
    k = 2.0 * math.pi * f0_hz / C_BLOOD
    gk = (KAPPA_RBC - KAPPA_PLASMA) / KAPPA_PLASMA
    gr = 3.0 * (RHO_RBC - RHO_PLASMA) / (2.0 * RHO_RBC + RHO_PLASMA)
    f_pi = (k**2 * RBC_VOLUME_M3 / (4.0 * math.pi)) * abs(gk - gr)
    sigma_b = f_pi**2  # m^2 / sr
    n_rbc = hct / RBC_VOLUME_M3  # m^-3
    return float(s_agg * n_rbc * sigma_b * percus_yevick_w(hct))


def brain_bsc(f0_hz: float) -> float:
    """Brain parenchyma backscatter coefficient in m^-1 sr^-1 (for tissue clutter modelling)."""
    eta_cm = BRAIN_BSC_5MHZ_CM_SR * (f0_hz / 5.0e6) ** BRAIN_BSC_EXP
    return float(eta_cm * 100.0)


def element_directivity_weights(
    vox_xyz_m: np.ndarray,
    elem_yz_m: np.ndarray,
    f0_hz: float,
    *,
    el_width_m: float = 2.00e-3,
    c_ref: float = 1540.0,
    signed: bool = False,
) -> np.ndarray:
    """2D rectangular finite-element directivity d_e(r) for shape (N_vox, N_el):
      d_e(r) = cos(theta) * sinc(w sin(theta_y) / lam) * sinc(w sin(theta_z) / lam)
    (baffled rectangular piston model; Selfridge et al. 1980).
    When `signed=True`, preserves negative side-lobe polarity for uniform vs. matched DAS."""
    vox = np.asarray(vox_xyz_m, dtype=np.float64)
    el = np.asarray(elem_yz_m, dtype=np.float64)
    lam = c_ref / f0_hz
    dx = np.maximum(vox[:, 0:1], 1e-4)
    dy = vox[:, 1:2] - el[None, :, 0]
    dz = vox[:, 2:3] - el[None, :, 1]
    dist = np.sqrt(dx**2 + dy**2 + dz**2)
    cos_th = dx / dist
    sin_ty = np.abs(dy) / dist
    sin_tz = np.abs(dz) / dist
    # numpy.sinc(u) = sin(pi u)/(pi u)
    w_dir = cos_th * np.sinc((el_width_m / lam) * sin_ty) * np.sinc((el_width_m / lam) * sin_tz)
    return w_dir if signed else np.maximum(w_dir, 0.0)


def compute_ct_eikonal_delays(
    vox_xyz_m: np.ndarray,
    elem_yz_m: np.ndarray,
    c_vol: np.ndarray,
    xo_m: np.ndarray,
    uo_m: np.ndarray,
    n_steps: int = 32,
) -> np.ndarray:
    """Straight-ray first-order eikonal one-way travel time tau(n_vox, n_el) [s] through CT `c_vol`."""
    vox = np.asarray(vox_xyz_m, dtype=np.float64)
    el = np.asarray(elem_yz_m, dtype=np.float64)
    n_vox = vox.shape[0]
    n_el = el.shape[0]
    dx_o = float(xo_m[1] - xo_m[0])
    du_o = float(uo_m[1] - uo_m[0])
    x0, u0 = float(xo_m[0]), float(uo_m[0])
    inv_c = 1.0 / np.maximum(c_vol.astype(np.float32), 1000.0)

    dx = vox[:, 0:1]
    dy = vox[:, 1:2] - el[None, :, 0]
    dz = vox[:, 2:3] - el[None, :, 1]
    dist = np.sqrt(dx**2 + dy**2 + dz**2)

    s_grid = (np.arange(n_steps, dtype=np.float64) + 0.5) / n_steps
    mean_inv_c = np.zeros((n_vox, n_el), dtype=np.float64)
    nx_c, ny_c, nz_c = inv_c.shape
    for s in s_grid:
        ix = np.clip(np.rint((s * dx - x0) / dx_o).astype(np.int32), 0, nx_c - 1)
        iy = np.clip(np.rint((el[None, :, 0] + s * dy - u0) / du_o).astype(np.int32), 0, ny_c - 1)
        iz = np.clip(np.rint((el[None, :, 1] + s * dz - u0) / du_o).astype(np.int32), 0, nz_c - 1)
        mean_inv_c += inv_c[ix, iy, iz]
    mean_inv_c /= n_steps
    return (dist * mean_inv_c).astype(np.float64)

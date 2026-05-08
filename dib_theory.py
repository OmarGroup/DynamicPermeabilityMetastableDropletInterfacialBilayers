"""
dib_theory.py
=============
Shared functions for reproducing the numerical figures in:

    "Dynamic Permeability in Metastable Droplet Interfacial Bilayers"
    Sarma, King et al., Soft Matter (2026)

This module implements the core quantities of the paper:

  - The critical radius Rc(t) from Ostwald ripening (Eq. 23)
  - The 2D LSW universal scaling function N(x) (Eq. S14, d=2)
  - The dimensionless membrane permeability kappa(t/tau_P) (Eq. 24)
  - Numerical integration of the acceptor dye density rho_a(t) (Eq. 4)

All length scales are non-dimensionalised by the initial critical pore
radius R0.  All times labelled t/tau_P are in units of the pore-growth
timescale tau_P = R0^3 / (M0 * sigma); times labelled t/tau_D are in
units of the dye-diffusion timescale tau_D = h*V / (2*S*phi0*D0_alpha).
The Peclet number Pe = tau_D / tau_P links the two timescales (Eq. 4).

Dependencies: numpy, scipy, numba
"""

import numpy as np
from scipy import integrate, interpolate
from numba import njit


# ---------------------------------------------------------------------------
# 1.  Critical radius Rc(t) — Ostwald ripening in 2D  (Eq. 23)
# ---------------------------------------------------------------------------

def find_Rc(t_vals, R0_over_ell, tol=1e-8, max_iter=100):
    """Solve for the dimensionless critical radius Rc(t) = Rc(t) / R0.

    Solves the implicit equation (Eq. 23) for the time-dependent critical
    pore radius under Ostwald ripening:

        3 * Rc^3 * [3*ln(Rc * R0/ell) + k] = -4 * t/tau_P + 3*k

    where k = 3*ln(R0/ell) - 1 and ell is the bilayer radius (taken as
    the upper boundary for the membrane tension, see Eq. 18).

    Uses Newton-Raphson iteration, continuing from the previous solution
    as an initial guess to follow the branch stably.

    Parameters
    ----------
    t_vals : array_like
        1-D array of dimensionless times t/tau_P, in ascending order.
    R0_over_ell : float
        Ratio R0 / ell.  Must satisfy R0_over_ell << 1 (pores small
        compared with the bilayer radius, see text below Eq. 23).
        Typical value used in the paper: 10e-5.
    tol : float, optional
        Convergence tolerance for Newton-Raphson (default 1e-8).
    max_iter : int, optional
        Maximum Newton-Raphson iterations per time step (default 100).

    Returns
    -------
    R_vals : ndarray
        Array of Rc values (dimensionless, in units of R0), same length
        as t_vals.  Entries are NaN where the solver did not converge.
    """
    D = 3 * (3 * np.log(R0_over_ell) - 1)  # constant k in Eq. 23

    def f(R_bar, t_bar):
        return 3 * (R_bar**3) * (3 * np.log(R_bar * R0_over_ell) - 1) + 4 * t_bar - D

    def df(R_bar):
        if R_bar <= 0:
            return np.inf
        return 27 * R_bar**2 * np.log(R_bar * R0_over_ell)

    R_vals = []
    R_guess = 0.01

    for t in t_vals:
        R_bar = R_guess
        for _ in range(max_iter):
            if R_bar <= 0:
                R_bar = np.nan
                break
            f_val = f(R_bar, t)
            df_val = df(R_bar)
            if abs(df_val) < 1e-12:
                R_bar = np.nan
                break
            R_new = R_bar - f_val / df_val
            if abs(R_new - R_bar) < tol:
                R_bar = R_new
                break
            R_bar = R_new
        R_vals.append(R_bar)
        R_guess = R_bar

    return np.array(R_vals)


@njit
def find_Rc_fast(t_vals, R0_over_ell, tol=1e-8, max_iter=100):
    """Numba-accelerated version of find_Rc for use in nested loops.

    Identical algorithm to find_Rc; compiled with @njit for performance
    in figures 6a, 6b, and 7 where Rc must be evaluated on large arrays
    over many (x0, Pe) combinations.

    Parameters
    ----------
    t_vals : 1-D numpy array of float64
        Dimensionless times t/tau_P.
    R0_over_ell : float
        Ratio R0 / ell (see find_Rc).
    tol, max_iter : float, int
        Newton-Raphson convergence parameters.

    Returns
    -------
    R_vals : 1-D numpy array of float64
        Dimensionless critical radii Rc/R0.
    """
    C = 3 * (3 * np.log(R0_over_ell) - 1)
    R_vals = np.empty(len(t_vals))
    R_guess = 0.01

    for i in range(len(t_vals)):
        t = t_vals[i]
        R_bar = R_guess
        for _ in range(max_iter):
            if R_bar <= 0:
                R_bar = np.nan
                break
            f_val = 3 * (R_bar**3) * (3 * np.log(R_bar * R0_over_ell) - 1) + 4 * t - C
            df_val = 27 * R_bar**2 * np.log(R_bar * R0_over_ell)
            if abs(df_val) < 1e-12:
                R_bar = np.nan
                break
            R_new = R_bar - f_val / df_val
            if abs(R_new - R_bar) < tol:
                R_bar = R_new
                break
            R_bar = R_new
        R_vals[i] = R_bar
        R_guess = R_bar

    return R_vals


# ---------------------------------------------------------------------------
# 2.  Universal scaling function N(x) and permeability integral  (Eqs. 22, 24, S14)
# ---------------------------------------------------------------------------

# Normalisation constant C_N chosen so that
#   integral_0^{3/2} C_N * N(x) * pi * x^2 dx = 1  (= phi_0 after rescaling).
# This value was computed numerically for d = 2.
_C_N = 4.3691


def _lsw_integrand(x):
    """Integrand pi * x^2 * N(x) appearing in the permeability (Eq. 24).

    The universal scaling function N(x) for d = 2 is given by Eq. (S14):

        N(x) = C * x^2 * (3/2 - x)^{-28/9} * (3 + x)^{-17/9} * exp(-2 / (3 - 2x))

    valid for 0 < x < 3/2.  The factor pi*x^2 converts from the number
    distribution n(R) to an area fraction (see Eq. 2).
    """
    return _C_N * x**4 * np.pi * (1.5 - x)**(-28/9) * (3 + x)**(-17/9) * np.exp(-2 / (3 - 2*x))


def build_permeability_interpolator(n_points=500):
    """Pre-compute and return an interpolator for the permeability integral.

    The dimensionless permeability (Eq. 24) is:

        kappa(t/tau_P) = integral_{x_alpha}^{3/2} pi * x^2 * N(x) dx

    where x_alpha(t) = r_alpha / Rc(t).  This function pre-computes the
    *cumulative* integral from 0 to x on a fine grid and returns a
    scipy interpolator, so that kappa can be evaluated cheaply over large
    arrays without repeated calls to quad().

    Parameters
    ----------
    n_points : int, optional
        Number of quadrature points on [0, 3/2] (default 500).

    Returns
    -------
    interp : scipy.interpolate.interp1d
        Interpolator: interp(x_alpha) returns the integral from 0 to
        x_alpha, clamped to [0, 1] outside [0, 3/2].
    """
    x_grid = np.linspace(0, 1.5, n_points)
    y_grid = np.array([integrate.quad(_lsw_integrand, 0, x)[0] for x in x_grid])
    return interpolate.interp1d(x_grid, y_grid, bounds_error=False, fill_value=(0.0, 1.0))


def permeability(x_alpha, interp=None):
    """Dimensionless permeability kappa^alpha as a function of x_alpha = r_alpha / Rc.

    Evaluates Eq. (24):  kappa = 1 - integral_0^{x_alpha} pi x^2 N(x) dx

    (The integral from x_alpha to 3/2 equals 1 minus the integral from 0
    to x_alpha, since the full distribution integrates to 1 by construction.)

    Parameters
    ----------
    x_alpha : array_like
        Dimensionless particle size r_alpha / Rc(t).  May be any shape.
    interp : callable or None
        Pre-built interpolator from build_permeability_interpolator().
        If None, one is built on the fly (slower for repeated calls).

    Returns
    -------
    kappa : ndarray
        Dimensionless permeability, same shape as x_alpha.
        Values are in [0, 1].
    """
    if interp is None:
        interp = build_permeability_interpolator()
    return 1.0 - interp(np.asarray(x_alpha))


# ---------------------------------------------------------------------------
# 3.  Acceptor dye density  (Eq. 4)
# ---------------------------------------------------------------------------

@njit
def solve_rho(K_vals, delta_t, initial=0.0):
    """Forward-Euler integration of the acceptor dye density (Eq. 4).

    Integrates:
        d rho_a / dt = kappa(t * Pe) * (1 - rho_a)

    where kappa is the dimensionless permeability and t is in units of
    tau_D.  The Euler step is:
        rho_a[k+1] = rho_a[k] + delta_t * K[k] * (1 - rho_a[k])

    Parameters
    ----------
    K_vals : ndarray, shape (n_i, n_j, n_steps)
        Permeability array over a grid of (x0, Pe) values and time steps.
        K_vals[i, j, k] = kappa for particle size index i, Pe index j,
        at time step k.
    delta_t : float
        Uniform time step in units of tau_D.
    initial : float, optional
        Initial acceptor density (default 0).

    Returns
    -------
    rho_super : ndarray, same shape as K_vals
        Acceptor density rho_a^alpha(t) for each (x0, Pe, t).
    """
    n_i, n_j, n_steps = K_vals.shape
    rho_super = np.zeros((n_i, n_j, n_steps))
    for i in range(n_i):
        for j in range(n_j):
            rho_A = np.zeros(n_steps)
            rho_A[0] = initial
            for k in range(n_steps - 1):
                rho_A[k + 1] = rho_A[k] + delta_t * K_vals[i, j, k] * (1.0 - rho_A[k])
            rho_super[i, j, :] = rho_A
    return rho_super


@njit
def find_t50(rho_super, t_bar):
    """Find the time t50 at which rho_a first reaches 0.5  (Fig. 6, 7).

    Parameters
    ----------
    rho_super : ndarray, shape (n_i, n_j, n_t)
        Acceptor density from solve_rho.
    t_bar : 1-D ndarray
        Time array in units of tau_D, length n_t.

    Returns
    -------
    cross : ndarray, shape (n_i, n_j)
        t50 / tau_D for each (x0, Pe) combination.
        NaN where rho_a never reaches 0.5 within t_bar.
    """
    n_i, n_j, n_t = rho_super.shape
    cross = np.full((n_i, n_j), np.nan)
    for i in range(n_i):
        for j in range(n_j):
            for k in range(n_t):
                if rho_super[i, j, k] >= 0.5:
                    cross[i, j] = t_bar[k]
                    break
    return cross

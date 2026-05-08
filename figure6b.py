"""
figure6b.py
===========
Reproduces the bottom panel of Fig. 6 of:

    "Dynamic Permeability in Metastable Droplet Interfacial Bilayers"
    Sarma, King et al., Soft Matter (2026)

Figure description
------------------
Half-transport time t50 / tau_D as a function of Peclet number Pe, for
six values of scaled particle size x0 = r_alpha / R0.

At large Pe all curves plateau to ln(2) (diffusion-limited transport).
At small Pe the curves scale as t50 / tau_D ~ Pe^{-1} (pore-growth
limited transport).

Note: Approximation used for x0 = 10, 25, 100
-----------------------------------------
Directly computing the full (x0, Pe, t) grid for large x0 is
computationally expensive because it requires very long t_bar arrays.
Instead, we exploit the observation that the t50(Pe) curve for large x0
has the same shape as the x0 = 2.5 curve, shifted horizontally on the
log-Pe axis.  The shifts (factors of 64, 900, 48500 applied to Pe) were
verified by running the full computation at these x0 values.

Output
------
Displays the figure; save manually or add plt.savefig() as desired.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
from scipy import integrate, interpolate

from dib_theory import find_Rc_fast, solve_rho, find_t50, _C_N

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
R0_OVER_ELL = 10e-5

# Directly computed x0 values
X0_DIRECT = np.array([0.3, 1.3, 2.5])

# Pe values: 100 log-spaced points from 10^{-2} to 10^6
PE_VALS = np.logspace(-2, 6, 100)

T_BAR = np.linspace(0.01, 2e3, 285_000)  # t / tau_D

# Horizontal shift factors for x0 = 10, 25, 100 (verified numerically).
# Each factor s means the curve for large x0 equals the x0 = 2.5 curve
# plotted against Pe * s.
SHIFT_FACTORS = {10: 64, 25: 900, 100: 48_500}

COLORS = ['indigo', 'darkmagenta', 'mediumvioletred',
          'orangered', 'orange', 'sandybrown']

# ---------------------------------------------------------------------------
# Build permeability interpolator
# ---------------------------------------------------------------------------
def _integrand(x):
    return _C_N * x**4 * np.pi * (1.5 - x)**(-28/9) * (3 + x)**(-17/9) * np.exp(-2 / (3 - 2*x))

x_grid = np.linspace(0, 1.5, 200)
y_grid = np.array([integrate.quad(_integrand, 0, x)[0] for x in x_grid])
interp_func = interpolate.interp1d(x_grid, y_grid,
                                   bounds_error=False, fill_value=(0.0, 1.0))

# ---------------------------------------------------------------------------
# Compute t50(Pe) for the three directly computed x0 values
# ---------------------------------------------------------------------------
tp_array = [T_BAR * Pe for Pe in PE_VALS]
R_vals = np.array([find_Rc_fast(tp, R0_OVER_ELL) for tp in tp_array])
# R_vals: (n_Pe, n_t)

x_alpha = X0_DIRECT[:, np.newaxis, np.newaxis] / R_vals  # (n_x0, n_Pe, n_t)

f_vals = interp_func(x_alpha)
K_vals = (1.0 - f_vals).astype(np.float64)

delta_t = T_BAR[1] - T_BAR[0]
rho_super = solve_rho(K_vals, delta_t, initial=0.0)
t50 = find_t50(rho_super, T_BAR)   # shape (n_x0, n_Pe)

# t50 slices for x0 = 0.3, 1.3, 2.5  (Pe along axis 1)
p_slice_03  = pd.Series(t50[0, :]).interpolate().to_numpy()
p_slice_13  = pd.Series(t50[1, :]).interpolate().to_numpy()
p_slice_25  = pd.Series(t50[2, :]).interpolate().to_numpy()

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "axes.labelsize": 15,
    "font.size": 15,
})

plt.figure(dpi=300, figsize=(3, 3))

plt.plot(PE_VALS, p_slice_03, color=COLORS[0], linewidth=2.5, label=r'$0.3$')
plt.plot(PE_VALS, p_slice_13, color=COLORS[1], linewidth=2.5, label=r'$1.3$')
plt.plot(PE_VALS, p_slice_25, color=COLORS[2], linewidth=2.5, label=r'$2.5$')

# Approximate large-x0 curves by horizontal shift of x0 = 2.5 curve
for (x0, shift), color, label in zip(SHIFT_FACTORS.items(),
                                     COLORS[3:],
                                     ['$10$', '$25$', '$100$']):
    plt.plot(PE_VALS * shift, p_slice_25,
             color=color, linewidth=2.5, label=label)

# ln(2) reference line
plt.axhline(np.log(2), linestyle='dotted', linewidth=2, color='skyblue')

# Slope -1 guide line
x_ref = 419_500.0
x_seg = np.array([x_ref, x_ref * 10**0.5])
y_seg = (x_seg / x_seg[0])**(-1) * x_seg[0]**3
plt.loglog(x_seg, y_seg / 1e15, 'k-', linewidth=2)
plt.text(x_ref + 1e6, y_seg[0] / 2e15, r'$\sim\,\mathrm{Pe}^{-1}$', fontsize=12)

plt.xscale('log')
plt.yscale('log')
plt.xlabel('Pe', fontsize=20)
plt.ylabel(r'$t_{50}/\tau_D$', fontsize=20)
plt.xlim(7.5e-3, 6e10)
plt.ylim(0.5, 2e3)
plt.legend(fontsize=10, handlelength=0.8,
           title=r'$x_0$', title_fontsize=12,
           bbox_to_anchor=(1.28, 0.85))
plt.tight_layout()
plt.show()

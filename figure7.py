"""
figure7.py
==========
Reproduces Fig. 7 of:

    "Dynamic Permeability in Metastable Droplet Interfacial Bilayers"
    Sarma, King et al., Soft Matter (2026)

Figure description
------------------
Half-transport time t50 / tau_D as a function of x0 = r_alpha / R0 for
fixed membrane properties (constant tau_P), i.e. with the pore growth
rate independent of particle size.

This corresponds to taking Pe proportional to x0 (Stokes-Einstein
diffusion, D_alpha ~ 1/r_alpha, so Pe ~ tau_D ~ r_alpha ~ R0 * x0).
Each curve corresponds to a fixed ratio vP / vD = Pe / x0, where:

    vP = r_alpha / tau_P  (pore growth velocity)
    vD = R0 / tau_D       (dye diffusion velocity)

The result is t50 / tau_D ~ x0^2 (rather than x0^3 as in Fig. 6a),
because increasing x0 at fixed vP/vD also slows the diffusion.

Note
------------
To produce figure as in the paper evaluate this script with
Rc on a (x0, vP/vD) grid with 50 x 6 values and 8.5 million time steps per Pe curve. 
To reduce the run time here we used 100x fewer time steps resulting in some numerical
errors for large vP/vD. 

Output
------
Displays the figure; save manually or add plt.savefig() as desired.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy import integrate, interpolate

from dib_theory import find_Rc_fast, solve_rho, find_t50, _C_N

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
R0_OVER_ELL = 10e-5

X0 = np.logspace(np.log10(0.5), 3, 50)   # particle sizes

# vP / vD values (equivalently, Pe / x0 held fixed per curve)
VP_OVER_VD = np.array([0.5, 5.0, 25.0, 100.0, 500]) # removed the final point (2500) because reduction in resolution causes numerical error discussed in readme

T_BAR = np.linspace(0.003, 1e3, 850000)   # t / tau_D 100 times less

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
# Build (x0, vP/vD, t) grid
#
# For each x0[i] and vP/vD[j], Pe = (vP/vD[j]) * x0[i],
# so t/tau_P = Pe * t/tau_D = vP/vD[j] * x0[i] * t/tau_D.
# ---------------------------------------------------------------------------
# tp_array[i][j] = t/tau_P array for x0[i], vP/vD[j]

tp_array = [[T_BAR * VP_OVER_VD[j] * X0[i]
             for j in range(len(VP_OVER_VD))]
            for i in range(len(X0))]

R_vals = np.array([[find_Rc_fast(tp, R0_OVER_ELL) for tp in row]
                    for row in tp_array])
# R_vals shape: (n_x0, n_vp, n_t)

x_alpha = X0[:, np.newaxis, np.newaxis] / R_vals   # (n_x0, n_vp, n_t)

f_vals = interp_func(x_alpha)
K_vals = (1.0 - f_vals).astype(np.float64)

delta_t = T_BAR[1] - T_BAR[0]
rho_super = solve_rho(K_vals, delta_t, initial=0.0)

# t50[i, j] = t50/tau_D for x0[i], vP/vD[j]
t50 = find_t50(rho_super, T_BAR)

# t50 slices along x0 axis for each vP/vD value
t_slices = [t50[:, j] for j in range(len(VP_OVER_VD))]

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

cmap = cm.get_cmap('RdPu')
colors = cmap(np.linspace(0.1, 0.7, len(VP_OVER_VD)))

plt.figure(dpi=300, figsize=(3, 3))

for j, (t_slice, vp_vd) in enumerate(zip(t_slices, VP_OVER_VD)):
    plt.plot(X0, t_slice,
             color=colors[j], linewidth=2.5, label=str(vp_vd))

# ln(2) reference line
plt.axhline(np.log(2), linestyle='dotted', color='skyblue', linewidth=1.5)

# Slope-2 guide line
x_ref = 100.0
x_seg = np.array([x_ref, x_ref * 10**0.25])
y_seg = (x_seg / x_seg[0])**2 * x_seg[0]**2
plt.plot(x_seg, y_seg / 1000, 'k-', linewidth=2)
plt.text(x_ref + 40, y_seg[0] / 900, r'$\sim x_0^2$', fontsize=12)

plt.xlabel(r'$x_0$', fontsize=20)
plt.ylabel(r'$t_{50}/\tau_D$', fontsize=20)
plt.xscale('log')
plt.yscale('log')
plt.xlim(0.5, 1e3)
plt.ylim(0.5, 2e4)
plt.legend(fontsize=10, handlelength=0.8,
           title=r'$v_P/v_D$', title_fontsize=12,
           bbox_to_anchor=(0.99, 0.85))
plt.tight_layout()
plt.show()

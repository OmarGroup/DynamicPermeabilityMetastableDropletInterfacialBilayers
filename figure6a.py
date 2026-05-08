"""
figure6a.py
===========
Reproduces the top panel of Fig. 6 of:

    "Dynamic Permeability in Metastable Droplet Interfacial Bilayers"
    Sarma, King et al., Soft Matter (2026)

Figure description
------------------
Half-transport time t50 / tau_D (the time at which rho_a = 0.5) as a
function of dimensionless particle size x0 = r_alpha / R0, for six
values of Peclet number Pe = tau_D / tau_P.

The scaling t50 / tau_D ~ x0^3 (from the Ostwald ripening growth law
Rc ~ t^{1/3}, Eq. 23) is annotated on the plot.  At small x0 all
curves plateau to ln(2), corresponding to purely exponential density
growth when kappa = 1 at early times.

The calculation uses the full numerical solution of Eq. (4) over a
(x0, Pe, t) grid, accelerated with Numba.

Note
------------
To obtain figures as in the paper evaluate this script with Rc on 
a grid of ~100 x0 values x 6 Pe values x 9.75 million time steps.  
This can result in large runtimes so here we reduced the number of 
time steps bu 100x, which introduces some numerical errors. 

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

PE_VALS = np.array([1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3])

# Particle sizes: 100 log-spaced values from x0 = 0.5 to 10^5
X0 = np.logspace(np.log10(0.5), 5, 100)

# Time array in units of tau_D - low resolution used for demonstration. This can introduce errors compared to paper figure where 100x more values were used. 
T_BAR = np.linspace(0.01, 5e5, 97500)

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
# Compute Rc over (Pe, t/tau_P) grid
# ---------------------------------------------------------------------------
# tp_array[j] = t/tau_P for Pe[j], shape (n_t,)
tp_array = [T_BAR * Pe for Pe in PE_VALS]
R_vals = np.array([find_Rc_fast(tp, R0_OVER_ELL) for tp in tp_array])
# R_vals shape: (n_Pe, n_t)

# x_alpha[i, j, k] = x0[i] / Rc[j, k]
x_alpha = X0[:, np.newaxis, np.newaxis] / R_vals   # (n_x0, n_Pe, n_t)

# ---------------------------------------------------------------------------
# Permeability and density
# ---------------------------------------------------------------------------
f_vals = interp_func(x_alpha)         # integral from 0 to x_alpha
K_vals = (1.0 - f_vals).astype(np.float64)  # kappa: Eq. 24

delta_t = T_BAR[1] - T_BAR[0]
rho_super = solve_rho(K_vals, delta_t, initial=0.0)

# t50[i, j] = t/tau_D at which rho_a = 0.5 for x0[i], Pe[j]
t50 = find_t50(rho_super, T_BAR)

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

cmap = cm.get_cmap('BuPu')
colors = cmap(np.linspace(0.2, 0.9, len(PE_VALS)))

plt.figure(dpi=300, figsize=(3, 3))

for j in range(len(PE_VALS)):
    label = rf'$10^{{{int(np.log10(PE_VALS[j]))}}}$'
    plt.plot(X0, t50[:, j], linewidth=2.5, color=colors[j], label=label)

# ln(2) reference line
plt.axhline(np.log(2), linestyle='dotted', color='skyblue', linewidth=1.5)

# Slope-3 guide line
x_ref = 30.0
x_seg = np.array([x_ref, x_ref * 10**0.3])
y_seg = (x_seg / x_seg[0])**3 * x_seg[0]**3
plt.plot(x_seg / 1.4, y_seg / 1000, 'k-', linewidth=2)
plt.text(x_ref - 3, y_seg[0] / 1000, r'$\sim x_0^3$', fontsize=12)

plt.xlabel(r'$x_0$', fontsize=20)
plt.ylabel(r'$t_{50}/\tau_D$', fontsize=20)
plt.xscale('log')
plt.yscale('log')
plt.xlim(0.5, 100)
plt.ylim(0.5, 2e5)
plt.legend(fontsize=10, handlelength=0.8,
           title='Pe', title_fontsize=12,
           bbox_to_anchor=(0.99, 0.85))
plt.tight_layout()
plt.show()

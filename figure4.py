"""
figure4.py
==========
Reproduces Fig. 4 of:

    "Dynamic Permeability in Metastable Droplet Interfacial Bilayers"
    Sarma, King et al., Soft Matter (2026)

Figure description
------------------
Dimensionless membrane permeability kappa^alpha as a function of
dimensionless time t / tau_P, for six values of scaled particle size
x0 = r_alpha / R0 spanning four orders of magnitude.

The permeability is computed from Eq. (24):

    kappa^alpha(t/tau_P) = integral_{x_alpha(t)}^{3/2} pi*x^2*N(x) dx

where x_alpha(t) = x0 / Rc(t) and Rc(t) is the dimensionless critical
radius from Eq. (23).  In the Ostwald ripening mechanism the total pore
area fraction is conserved, so all curves plateau to unity.

Output
------
Displays the figure; save manually or add plt.savefig() as desired.
"""

import numpy as np
import matplotlib.pyplot as plt

from dib_theory import find_Rc, build_permeability_interpolator

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
R0_OVER_ELL = 10e-5   # R0 / ell (see Eq. 23)
PE = 1.0              # Peclet number Pe = tau_D / tau_P

# Particle sizes x0 = r_alpha / R0 to plot
X0_VALS = [0.3, 1.3, 2.5, 10.0, 25.0, 100.0]

# Time arrays t / tau_D for each x0 (chosen to cover the full rise of kappa)
T_ARRAYS = [
    np.linspace(0.001, 500,    100_000),   # x0 = 0.3
    np.linspace(0.001, 800,     80_000),   # x0 = 1.3
    np.linspace(1,     1e4,     80_000),   # x0 = 2.5
    np.linspace(1,     5e5,    500_000),   # x0 = 10
    np.linspace(25,    1e7,    300_000),   # x0 = 25
    np.linspace(25,    8e7,    900_000),   # x0 = 100
]

COLORS = ['indigo', 'darkmagenta', 'mediumvioletred',
          'orangered', 'orange', 'sandybrown']

# ---------------------------------------------------------------------------
# Build the permeability interpolator once
# ---------------------------------------------------------------------------
interp = build_permeability_interpolator()

# ---------------------------------------------------------------------------
# Compute permeability for each particle size
# ---------------------------------------------------------------------------
# t/tau_P = Pe * t/tau_D;  x_alpha = x0 / Rc(t/tau_P)
Kappa = []
T_P_arrays = []

for x0, t_D in zip(X0_VALS, T_ARRAYS):
    t_P = t_D * PE
    Rc = find_Rc(t_P, R0_OVER_ELL)
    x_alpha = x0 / Rc
    kappa = 1.0 - interp(x_alpha)          # Eq. 24: kappa = 1 - F(x_alpha)
    Kappa.append(kappa)
    T_P_arrays.append(t_P)

# ---------------------------------------------------------------------------
# Pad arrays to extend cleanly to the plot limits
# ---------------------------------------------------------------------------
t_min_P = T_P_arrays[0][0]
t_max_P = T_P_arrays[-1][-1]

K_plot = []
T_plot = []
for kappa, t_P in zip(Kappa, T_P_arrays):
    K_plot.append(np.concatenate(([kappa[0]],  kappa, [1.0])))
    T_plot.append(np.concatenate(([t_min_P],   t_P,   [t_max_P])))

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "axes.labelsize": 18,
    "font.size": 18,
})

plt.figure(dpi=300, figsize=(5.5, 4))

for i, x0 in enumerate(X0_VALS):
    plt.plot(T_plot[i], K_plot[i],
             linewidth=5, color=COLORS[i], label=str(x0))

plt.xscale('log')
plt.xlabel(r'$t/\tau_P$', fontsize=30)
plt.ylabel(r'$\overline{\kappa}^\alpha$', fontsize=30)
plt.legend(ncol=1, handlelength=0.8, title=r'$x_0$',
           bbox_to_anchor=(1, 0.95), title_fontsize=25)
plt.xlim(1e-3, 1e8)
plt.xticks(fontsize=25)
plt.yticks(fontsize=25)
plt.tight_layout()
plt.show()

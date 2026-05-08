"""
figure5.py
==========
Reproduces Fig. 5 of:

    "Dynamic Permeability in Metastable Droplet Interfacial Bilayers"
    Sarma, King et al., Soft Matter (2026)

Figure description
------------------
Two-panel figure showing the dimensionless acceptor dye density
rho_a^alpha as a function of dimensionless time t / tau_D.

Left panel  — fixed x0 = 1.5, Pe varied over six decades.
Right panel — fixed Pe = 1, x0 varied over the same set as Fig. 4.

The density evolves according to Eq. (4):
    d rho_a / dt  =  kappa^alpha(t * Pe)  *  (1 - rho_a)

integrated by forward Euler with the permeability from Eq. (24).

Output
------
Displays the figure; save manually or add plt.savefig() as desired.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import LogNorm

from dib_theory import find_Rc, build_permeability_interpolator

# ---------------------------------------------------------------------------
# Shared parameters
# ---------------------------------------------------------------------------
R0_OVER_ELL = 10e-5   # R0 / ell (see Eq. 23)
interp = build_permeability_interpolator()

# ---------------------------------------------------------------------------
# Helper: integrate Eq. (4) for a single (x0, Pe) combination
# ---------------------------------------------------------------------------
def integrate_density(x0, Pe, t_D):
    """Return rho_a(t/tau_D) for given x0 and Pe.

    Parameters
    ----------
    x0 : float
        Dimensionless particle size r_alpha / R0.
    Pe : float
        Peclet number tau_D / tau_P.
    t_D : ndarray
        Uniformly spaced time array in units of tau_D.
    """
    t_P = t_D * Pe
    Rc = find_Rc(t_P, R0_OVER_ELL)
    x_alpha = x0 / Rc
    kappa = 1.0 - interp(x_alpha)

    dt = t_D[1] - t_D[0]
    rho = np.zeros(len(t_D))
    for k in range(len(t_D) - 1):
        rho[k + 1] = rho[k] + dt * kappa[k] * (1.0 - rho[k])
    return rho

# ---------------------------------------------------------------------------
# Left panel: vary Pe, fix x0 = 1.5
# ---------------------------------------------------------------------------
X0_LEFT = 1.5
PE_VALS = [1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3]

# A single t/tau_D array; rescale to t/tau_P per Pe inside loop
T_BASE = np.linspace(5e-4, 5e3, 500_000)

cmap_left = cm.get_cmap('BuPu')
colors_left = cmap_left(np.linspace(0.2, 1.0, len(PE_VALS)))

rho_left = []
for Pe in PE_VALS:
    rho_left.append(integrate_density(X0_LEFT, Pe, T_BASE))

# ---------------------------------------------------------------------------
# Right panel: vary x0, fix Pe = 1
# ---------------------------------------------------------------------------
PE_RIGHT = 1.0
X0_VALS = [0.3, 1.3, 2.5, 10.0, 25.0, 100.0]
T_ARRAYS_RIGHT = [
    np.linspace(1e-2, 5e3,   500_000),   # x0 = 0.3
    np.linspace(1e-2, 5e3,   500_000),   # x0 = 1.3
    np.linspace(1e-2, 5e3,   500_000),   # x0 = 2.5
    np.linspace(1,    5e5,  500_000),   # x0 = 10
    np.linspace(25,   1e7,  300_000),   # x0 = 25
    np.linspace(25,   8e7,  900_000),   # x0 = 100
]

COLORS_RIGHT = ['indigo', 'darkmagenta', 'mediumvioletred',
                'orangered', 'orange', 'sandybrown']

rho_right = []
t_right = []
for x0, t_D in zip(X0_VALS, T_ARRAYS_RIGHT):
    rho_right.append(integrate_density(x0, PE_RIGHT, t_D))
    t_right.append(t_D)

# ---------------------------------------------------------------------------
# Plot (full extent + safe legend space)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
})

fig, (ax1, ax2) = plt.subplots(1, 2, dpi=300, figsize=(16, 5))

# give global breathing room
fig.subplots_adjust(left=0.07, right=0.78, wspace=0.40)

# ---------------------------------------------------------------------------
# MOVE RIGHT PANEL FURTHER RIGHT (key fix)
# ---------------------------------------------------------------------------
pos2 = ax2.get_position()
ax2.set_position([pos2.x0 + 0.05, pos2.y0, pos2.width, pos2.height])

# ---------------------------------------------------------------------------
# LEFT PANEL
# ---------------------------------------------------------------------------
for i, Pe in enumerate(PE_VALS):
    label = rf'$10^{{{int(np.log10(Pe))}}}$'
    ax1.plot(T_BASE / Pe, rho_left[i],
             color=colors_left[i], linewidth=5, label=label)

ax1.set_xscale('log')
ax1.autoscale_view()

ax1.set_xlabel(r'$t/\tau_D$', fontsize=40)
ax1.set_ylabel(r'$\overline{\rho}_a^\alpha$', fontsize=40)

ax1.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])

ax1.legend(
    fontsize=20,
    handlelength=0.8,
    title='Pe',
    title_fontsize=25,
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    borderaxespad=0
)

# ---------------------------------------------------------------------------
# RIGHT PANEL
# ---------------------------------------------------------------------------
for i, x0 in enumerate(X0_VALS):
    ax2.plot(t_right[i], rho_right[i],
             color=COLORS_RIGHT[i], linewidth=5, label=str(x0))

ax2.set_xscale('log')
ax2.autoscale_view()

ax2.set_xlabel(r'$t/\tau_D$', fontsize=40)
ax2.set_ylabel(r'$\overline{\rho}_a^\alpha$', fontsize=40)

ax2.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])

ax2.legend(
    fontsize=20,
    handlelength=0.8,
    title=r'$x_0$',
    title_fontsize=25,
    loc='upper left',
    bbox_to_anchor=(1.02, 1.0),
    borderaxespad=0
)

ax1.tick_params(axis='both', which='major', labelsize=20)
ax2.tick_params(axis='both', which='major', labelsize=20)
plt.savefig("figure5_corrected.pdf", dpi=300, bbox_inches="tight")
plt.show()



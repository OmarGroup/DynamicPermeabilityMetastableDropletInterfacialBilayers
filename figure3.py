"""
figure3.py
==========
Reproduces Fig. 3 of:

    "Dynamic Permeability in Metastable Droplet Interfacial Bilayers"
    Sarma, King et al., Soft Matter (2026)

Figure description
------------------
Pore size distribution n(R, t) / C for the Ostwald ripening mechanism,
plotted as a function of pore radius R / R0 at five values of
dimensionless time t / tau_P.

The distribution is given by the 2D LSW universal scaling function N(x)
(Eq. S14) via the self-similar ansatz (Eq. 22):

    n(R, t) = N(R / Rc(t)) / Rc(t)^3

It is normalised so that the area under each curve is unity.
The critical radius Rc(t) is solved from Eq. (23).

Output
------
Displays the figure; save manually or add plt.savefig() as desired.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from scipy.integrate import quad

from dib_theory import find_Rc, _C_N

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
R0_OVER_ELL = 10e-5   # R0 / ell: ratio of initial critical pore radius to
                       # bilayer radius; must satisfy R0 << ell (Eq. 23)

T_VALS = np.array([0, 250, 500, 750, 1000])   # t / tau_P values to plot

# ---------------------------------------------------------------------------
# Compute Rc(t) for each time
# ---------------------------------------------------------------------------
Rc_vals = find_Rc(T_VALS, R0_OVER_ELL)

# ---------------------------------------------------------------------------
# Universal scaling function N(x) for d = 2  (Eq. S14)
# ---------------------------------------------------------------------------
def N(x):
    """2D LSW universal scaling function (Eq. S14 with d = 2)."""
    return (x**2
            * (1.5 - x)**(-28/9)
            * (3 + x)**(-17/9)
            * np.exp(-2 / (3 - 2*x)))


# Normalisation: integral_0^{3/2} N(x) dx  (used to set C in n = C*N/Rc^3)
norm, _ = quad(N, 0, 1.499)

# ---------------------------------------------------------------------------
# Build distribution curves
# ---------------------------------------------------------------------------
cmap = cm.get_cmap('YlGnBu_r')
colors = cmap(np.linspace(0.1, 0.7, len(T_VALS)))

R_curves = []
p_curves = []

for Rc in Rc_vals:
    C = Rc**2 / norm                          # normalisation constant
    R = np.linspace(0, 1.49 * Rc, 500)
    x = R / Rc
    p = C * N(x) / Rc**3
    # Append a zero endpoint so the curve closes cleanly at large R/R0
    R_curves.append(np.append(R, 6))
    p_curves.append(np.append(p, 0))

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

plt.figure(dpi=300)

for i, t in enumerate(T_VALS):
    plt.plot(R_curves[i], p_curves[i],
             linewidth=3.5, color=colors[i], label=str(t))

plt.xlabel(r'$R/R_0$', fontsize=20)
plt.ylabel(r'$n(R,t)\,/\,C$', fontsize=20)
plt.legend(fontsize=15, handlelength=0.7,
           title=r'$t/\tau_P$', title_fontsize=20)
plt.xlim(0, 6)
plt.tight_layout()
plt.show()

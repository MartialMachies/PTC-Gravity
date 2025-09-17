import numpy as np

import matplotlib.pyplot as plt
from math import pi

# ---------- 1. central charge from Casimir scaling ----------
rng   = np.random.default_rng(0)
c_true, e_bulk = 6.0, -0.25
L_vals = np.array([20, 24, 28, 32, 40, 48, 56])
E0     = e_bulk*L_vals - (pi*c_true)/(6*L_vals) + rng.normal(scale=1e-3, size=L_vals.size)

M      = np.column_stack([L_vals, 1/L_vals])
A, B   = np.linalg.lstsq(M, E0, rcond=None)[0]
c_fit  = -6*B/pi
print("central charge                 : c_fit = %.2f  (true 6)" % c_fit)

# ---------- 2. curvature radius fit -------------------------
R_true = 4.0
Npairs = 2000

# random points in upper half-space
p = rng.uniform(-1, 1, size=(Npairs, 2))
z = rng.uniform(0.2, 1.0, size=(Npairs, 1))
pts = np.hstack([p, z])

q_idx  = rng.permutation(Npairs)
pts_q  = pts[q_idx]

r2 = np.sum((pts - pts_q)**2, axis=1)
z1, z2 = pts[:,2], pts_q[:,2]
arg    = 1 + r2/(2*z1*z2)
d_syn  = R_true * np.arccosh(arg)

def mse(R):
    d_pred = R * np.arccosh(arg)
    return np.mean((d_syn - d_pred)**2)

R_scan = np.linspace(2.0, 6.0, 401)
err    = np.array([mse(R) for R in R_scan])
R_fit  = R_scan[np.argmin(err)]
print("best-fit R from least squares  : R_fit = %.2f  (true 4)" % R_fit)

# plot
plt.figure(figsize=(5,4))
plt.plot(R_scan, err, lw=2)
plt.axvline(R_true, color='k', ls='--', label='true R')
plt.axvline(R_fit,  color='r', ls='--', label='fit R')
plt.xlabel('R')
plt.ylabel('mean squared error')
plt.title('Least-squares determination of curvature radius')
plt.legend(); plt.tight_layout()
plt.savefig('R_fit_curve.png', dpi=120)
plt.show()

print("Plot saved to R_fit_curve.png")

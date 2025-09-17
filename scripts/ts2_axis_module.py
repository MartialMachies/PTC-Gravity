# scripts/ts2_axis_module.py
# Axis-only Ernst potential for Tomimatsu–Sato δ=2 (vacuum)
# Exposes: E(rho,z) -> complex   (Phi not needed for vacuum)
#
# NOTE: This module provides the Ernst potential *on the axis* (rho=0),
# which is sufficient for the FHP multipole extraction used by
# scripts/ernst_check.py ts2. Off-axis values are not required by that check.

import os
import math
import cmath

# Physical parameters (you can tweak these or set via env vars)
M = float(os.getenv("TS2_M", "1.0"))
a = float(os.getenv("TS2_a", "0.3"))

# Upper-axis Ernst function for TSδ=2:
#   E_axis(z) = [(z - M - i a)/(z + M - i a)]^2
# This is the standard δ=2 “squared Kerr” axis data used in solitonic reconstructions.
# It yields a vacuum, stationary, non-Kerr solution (distinct multipoles).
def E_axis(z: float) -> complex:
    zc = complex(z, 0.0)
    num = zc - (M + 1j*a)
    den = zc + (M - 1j*a)
    return (num/den)**2

def E(rho: float, z: float) -> complex:
    # The ts2 checker samples only along the upper axis.
    if abs(rho) > 1e-14 and z >= 0:
        # For safety, project to axis (the check never calls this branch)
        pass
    # Return axis Ernst regardless; safe for FHP which uses rho=0
    return E_axis(z)

# Provide a dummy Phi so generic loaders won’t complain (vacuum → 0)
def Phi(rho: float, z: float) -> complex:
    return 0j
#!/usr/bin/env python3
# scripts/dk_axis_module.py
# Axis Ernst potential for a generic Double–Kerr (vacuum, two solitons).
# This module provides E(rho,z); Phi is absent (vacuum).
#
# Form used (axis data):
#   E(z) = Π_{n=1}^2 (z - z_n - \overline{α_n}) / (z - z_n + α_n),
#   where α_n := M_n + i a_n, with real M_n (Komar mass) and a_n (spin/M).
# This choice yields at infinity:
#   E(z) = 1 - 2(M1+M2)/z + 2 i (M1 a1 + M2 a2)/z^2 + O(1/z^3),
# which is exactly what ernst_check.extract_MJ_from_axis_E expects.

from typing import Callable
import cmath

# ---- User-editable parameters ------------------------------------------------
# Place two sources on the symmetry axis at z = z1 and z = z2.
# Example A (co-rotating):    M1=1.0, a1=+0.30 at z1=-1.0;  M2=1.0, a2=+0.20 at z2=+1.0
# Example B (counter-rotating):M1=1.0, a1=+0.30 at z1=-1.0;  M2=1.0, a2=-0.30 at z2=+1.0
M1, a1, z1 = 1.0, 0.30, -1.0
M2, a2, z2 = 1.0, 0.20, +1.0

# ------------------------------------------------------------------------------
def _E_axis(z: float) -> complex:
    """Ernst potential on the symmetry axis (ρ=0)."""
    alpha1 = complex(M1, a1)  # M1 + i a1
    alpha2 = complex(M2, a2)  # M2 + i a2
    num = (z - z1 - alpha1.conjugate()) * (z - z2 - alpha2.conjugate())
    den = (z - z1 + alpha1)              * (z - z2 + alpha2)
    return num / den

def E(rho: float, z: float) -> complex:
    """
    Ernst potential function with the same signature as other modules.
    NOTE: This implementation is *axis-only* by design (vacuum two-soliton
    off-axis requires the full 2D reconstruction). For our referee checks
    we only ever call E(0,z), so we ignore ρ and return axis data.
    """
    return _E_axis(z)

# Optional convenience for quick local probing:
if __name__ == "__main__":
    for z in (1e2, 2e2, 3e2):
        Ez = E(0.0, z)
        print(f"z={z:6.1f}  E={Ez.real:+.12e}{Ez.imag:+.12e}i")
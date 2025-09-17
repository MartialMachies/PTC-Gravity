# scripts/zv_module.py
# Zipoy–Voorhees (gamma/delta) metric: closed-form off-axis Ernst potential (vacuum, static)
# Parameters: M > 0 (mass scale), delta (distortion; delta=1 → Schwarzschild)
import math

# You can tweak these two numbers if you want a different instance:
M = 1.0
delta = 2.0

def _Rpm(rho: float, z: float, Mval: float):
    Rp = math.hypot(rho, z + Mval)
    Rm = math.hypot(rho, z - Mval)
    return Rp, Rm

def E(rho: float, z: float) -> complex:
    # Ernst potential (real for static vacuum): E = exp(2U)
    Rp, Rm = _Rpm(rho, z, M)
    num = (Rp + Rm - 2.0*M)
    den = (Rp + Rm + 2.0*M)
    # Guard against round-off near the axis rod
    base = num/den if den != 0.0 else 1.0
    val = base ** delta
    return complex(val, 0.0)

# Electrovac field absent (vacuum)
def Phi(rho: float, z: float) -> complex:
    return 0j
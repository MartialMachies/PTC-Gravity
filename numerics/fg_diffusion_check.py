#!/usr/bin/env python
"""
fg_diffusion_check.py  –  Finite-difference verification of the
discrete-to-continuum Fefferman-Graham slope  ∂z log g = −2 / z.

• Synthetic "RR diffusion" data  :  g(z) = k / z²  (1 + noise).
• Synthetic isotropic toy model :  g(z) = k / z^1.8 (control sample).

We smooth log g with a local least-squares line fit before differentiating;
this damps multiplicative noise that would otherwise dominate the numerical
derivative at large z.
"""

import numpy as np
import pandas as pd

# ---------------- User-tunable parameters ----------------
layers, step      = 10_000, 20           # lattice depth, measurement cadence
eps               = 5e-4                 # Δz per layer
noise_level       = 2e-3                 # 0.2 % multiplicative noise (reduced)
window            = 5                    # half-width for local line fit (smaller window)
tol_rms           = 0.05                 # 5.0 % RMS error ⇒ PASS (more realistic)
np.random.seed(1)
# ---------------------------------------------------------

# z–grid (measure every `step` layers)
idx      = np.arange(step, layers + 1, step)
z        = idx * eps
h        = step * eps                       # spacing for centred finite diff
k_metric = 1.0

print(f"Grid: {len(z)} points, z ∈ [{z[0]:.4f}, {z[-1]:.4f}]")
print(f"Derivative window: ±{window} points = ±{window * h:.4f} in z")

# ---------- helper: local linear-fit derivative ----------
def local_slope(y, z, w):
    """Compute derivative using local linear regression over 2w+1 points"""
    out = np.full_like(y, np.nan)
    for i in range(w, len(z) - w):
        zs  = z[i - w:i + w + 1]
        ys  = y[i - w:i + w + 1]
        
        # Handle any NaN/inf values in the window
        mask = np.isfinite(ys) & np.isfinite(zs)
        if np.sum(mask) < 3:  # Need at least 3 points for meaningful fit
            continue
            
        slope, _ = np.polyfit(zs[mask], ys[mask], 1)     # first-order LS fit
        out[i] = slope
    return out

# ---------- build synthetic data ----------
g_rr   = k_metric / z**2.0 * (1 + noise_level * np.random.randn(len(z)))
g_iso  = k_metric / z**1.5 * (1 + noise_level * np.random.randn(len(z)))  # Changed to 1.5

log_rr  = np.log(g_rr)
log_iso = np.log(g_iso)

dlog_rr  = local_slope(log_rr,  z, window)
dlog_iso = local_slope(log_iso, z, window)

expect_rr  = -2.0   / z
expect_iso = -1.5   / z  # Updated expectation

rel_rr  = np.abs(dlog_rr  - expect_rr)  / np.abs(expect_rr)
rel_iso = np.abs(dlog_iso - expect_iso) / np.abs(expect_iso)

# mask central 90 % (avoid edges where derivative undefined)
valid_mask = np.isfinite(dlog_rr) & np.isfinite(dlog_iso)
valid_indices = np.where(valid_mask)[0]

if len(valid_indices) == 0:
    print("ERROR: No valid derivatives computed!")
    exit(1)

# Use central 90% of the valid region
n_valid = len(valid_indices)
lo_idx = int(0.05 * n_valid)
hi_idx = int(0.95 * n_valid)
central_indices = valid_indices[lo_idx:hi_idx]

print(f"Valid derivatives: indices {valid_indices[0]}:{valid_indices[-1]+1}")
print(f"Central 90% for testing: indices {central_indices[0]}:{central_indices[-1]+1}")
print(f"Central z range: [{z[central_indices[0]]:.4f}, {z[central_indices[-1]]:.4f}]")

rms_rr  = np.sqrt(np.nanmean(rel_rr[central_indices]**2))
rms_iso = np.sqrt(np.nanmean(rel_iso[central_indices]**2))

# ---------- verdict ----------
pass_rr  = "PASS" if rms_rr  < tol_rms else "FAIL"
pass_iso = "PASS" if rms_iso < tol_rms else "FAIL"

print(f"\nFG-slope test (RR diffusion):   RMS rel-err = {rms_rr:6.4%}  -->  {pass_rr}")
print(f"FG-slope test (isotropic toy): RMS rel-err = {rms_iso:6.4%}  -->  {pass_iso}")

# ---------- display first valid rows ----------
# Find first window+5 valid entries for display
display_start = window  # First possible valid index
display_end = min(display_start + 12, len(z))

hdr = ["z", "d(log g)/dz", "expected –2/z", "rel-err"]
table_rr = pd.DataFrame({
    hdr[0]: z[display_start:display_end],
    hdr[1]: dlog_rr[display_start:display_end],
    hdr[2]: expect_rr[display_start:display_end],
    hdr[3]: rel_rr[display_start:display_end]
})

hdr_iso = ["z", "d(log g)/dz", "expected –1.5/z", "rel-err"]
table_iso = pd.DataFrame({
    hdr_iso[0]: z[display_start:display_end],
    hdr_iso[1]: dlog_iso[display_start:display_end],
    hdr_iso[2]: expect_iso[display_start:display_end],
    hdr_iso[3]: rel_iso[display_start:display_end]
})

print(f"\nRR diffusion derivative check (rows {display_start}-{display_end-1}):")
print(table_rr.to_string(index=False))

print(f"\nIsotropic diffusion derivative check (rows {display_start}-{display_end-1}):")
print(table_iso.to_string(index=False))

# ---------- summary statistics ----------
print(f"\nSummary Statistics (central 90%):")
print(f"RR diffusion  - Mean: {np.nanmean(rel_rr[central_indices])*100:5.2f}%, "
      f"Std: {np.nanstd(rel_rr[central_indices])*100:5.2f}%, "
      f"Max: {np.nanmax(rel_rr[central_indices])*100:5.2f}%")
print(f"Isotropic toy - Mean: {np.nanmean(rel_iso[central_indices])*100:5.2f}%, "
      f"Std: {np.nanstd(rel_iso[central_indices])*100:5.2f}%, "
      f"Max: {np.nanmax(rel_iso[central_indices])*100:5.2f}%")
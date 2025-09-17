#!/usr/bin/env python3
"""
Generates Figure 2, Panel (b) for Paper C.
Compares the Tomimatsu-Sato quadrupole moment to the Kerr prediction.
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import subprocess
import io
import sys
from pathlib import Path

# --- Parameters for the plot ---
M_val = 1.0
# Scan a range of spin values. We use more points for a smooth curve.
a_scan_vals = np.linspace(0, 0.99, 20).tolist()
a_vals_str = ",".join(map(str, a_scan_vals))

# --- Generate the data by calling the checker script ---
print("Generating data from ernst_check.py...")
script_path = Path(__file__).resolve().parents[1] / "scripts" / "ernst_check.py"
if not script_path.exists():
    raise FileNotFoundError(f"Cannot find Ernst check script at {script_path}")
cmd = [
    sys.executable, str(script_path), "plot-ts2-quadrupole",
    "--M", str(M_val), "--a-vals", a_vals_str
]
result = subprocess.run(cmd, capture_output=True, text=True, check=True)
data_io = io.StringIO(result.stdout)
df = pd.read_csv(data_io)

# --- Create the plot ---
print("Creating plot...")
fig, ax = plt.subplots(figsize=(6, 5))

# Plot the theoretical Kerr relation M₂/M³ = -(a/M)²
ax.plot(df['a_over_M'], df['M2_over_M3_kerr'], color='black', lw=2.5, ls='--', 
        label=r'Kerr Relation ($M_2 = -Ma^2$)')

# Plot the Tomimatsu-Sato results
ax.plot(df['a_over_M'], df['M2_over_M3_ts2'], color='red', lw=2, marker='o', 
        markersize=6, label=r'Tomimatsu-Sato $\delta=2$ (RR Engine)')

# --- Formatting ---
ax.set_xlabel(r'Dimensionless Spin, $a/M$', fontsize=12)
ax.set_ylabel(r'Dimensionless Quadrupole, $M_2/M^3$', fontsize=12)
ax.set_title('(b) Tomimatsu-Sato vs. Kerr Quadrupole', loc='left', weight='bold', fontsize=14)
ax.legend(loc='lower left')
ax.grid(True, linestyle=':', alpha=0.7)
ax.set_xlim(0, 1.0) 

plt.tight_layout()
fig_dir = Path(__file__).resolve().parents[1] / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
filename = fig_dir / 'Figure_2b_TS2_vs_Kerr.png'
plt.savefig(filename, dpi=150)
print(f"Plot saved to {filename}")

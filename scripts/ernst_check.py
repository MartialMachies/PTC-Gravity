#!/usr/bin/env python3
# scripts/ernst_check.py — Referee-grade checks for stationary-axisymmetric RR reconstructions
'''
For checks based on asymptotics (z -> infinity), this simple identification r=R is exact.
It is not used for near-horizon checks where the full Boyer-Lindquist map is required.
'''

import argparse, math, cmath, importlib.util, sys
from pathlib import Path
import numpy as np
from dataclasses import dataclass
from typing import Callable, Tuple, Optional, List

PI = math.pi

# ---------- utilities ----------
def lsq_axis_series(f: Callable[[float], complex], zmin: float, zmax: float, K: int, npts: int=8) -> List[complex]:
    """
    Fit f(z) ~ sum_{k=0..K} c_k / z^{k+1} on the upper axis (rho=0, z>0).
    Returns [c0, c1, ..., cK] as complex numbers.
    """
    if npts < K+2: npts = K+2
    zs = [zmin + i*(zmax-zmin)/(npts-1) for i in range(npts)]
    # Build normal equations A^H A c = A^H y in C
    # We'll solve in R^2 by splitting Re/Im (simple, robust).
    A = [[(1.0/(z**(k+1))) for k in range(K+1)] for z in zs]
    y = [f(z) for z in zs]
    # Build real 2N x 2(K+1) system
    import numpy as np
    Ar = np.zeros((2*npts, 2*(K+1)))
    yr = np.zeros(2*npts)
    for i,(row,val) in enumerate(zip(A,y)):
        for k,ak in enumerate(row):
            Ar[2*i,   2*k  ] = ak.real
            Ar[2*i,   2*k+1] = -ak.imag
            Ar[2*i+1, 2*k  ] = ak.imag
            Ar[2*i+1, 2*k+1] =  ak.real
        yr[2*i]   = val.real
        yr[2*i+1] = val.imag
    coeff_vec, *_ = np.linalg.lstsq(Ar, yr, rcond=None)
    cs = [coeff_vec[2*k] + 1j*coeff_vec[2*k+1] for k in range(K+1)]
    return cs

def finite_diff(f: Callable[[float,float], complex], rho: float, z: float, h: float=1e-4) -> Tuple[complex,complex]:
    """central differences for ∂_rho f, ∂_z f."""
    dr = (f(rho+h,z)-f(rho-h,z))/(2*h)
    dz = (f(rho,z+h)-f(rho,z-h))/(2*h)
    return dr, dz

# ---------- analytic Kerr–Newman Ernst pair ----------
@dataclass
class KNParams:
    M: float
    a: float
    Q: float
    P: float = 0.0  # magnetic charge optional

def kerr_newman_ernst(kn: KNParams):
    Qc = kn.Q + 1j*kn.P
    def zeta(rho: float, z: float) -> complex:
        # Boyer-Lindquist spheroidal combination ζ = r + i a cosθ
        # In the far field / Ernst representation: use ρ = sqrt(r^2+a^2) sinθ, z = r cosθ ⇒ cosθ = z/r
        # We'll invert approximately: r = 0.5*(sqrt((sqrt(rho^2+z^2)-kn.a)**2 + rho^2) + sqrt((sqrt(rho^2+z^2)+kn.a)**2 + rho^2))
        # For checks based on asymptotics/axis this is sufficient; we never evaluate near horizon here.
        R = math.hypot(rho, z)
        r = R  # asymptotic identification (robust for our purposes)
        c = 0.0 if R==0 else z/R
        return r + 1j*kn.a*c
    def E(rho: float, z: float) -> complex:
        ζ = zeta(rho,z)
        return 1.0 - 2.0*kn.M/ζ + (Qc*Qc)/(ζ*ζ)
    def Phi(rho: float, z: float) -> complex:
        ζ = zeta(rho,z)
        return Qc/ζ
    return E, Phi

# ---------- asymptotic extractors ----------
def extract_MJ_from_axis_E(E: Callable[[float,float], complex], zmin=200.0, zmax=400.0) -> Tuple[float,float]:
    """
    On upper axis (rho=0, z>0): Re(E) = 1 - 2M/z + O(1/z^2), Im(E) = +2J/z^2 + O(1/z^3).
    Fit those coefficients.
    """
    def fR(z): return 1.0 - E(0.0, z).real
    def fI(z): return E(0.0, z).imag
    # simple linear least squares for c1/z + c2/z^2 on a grid
    import numpy as np
    zs = np.linspace(zmin, zmax, 16)
    X1 = np.vstack([1.0/zs, 1.0/(zs*zs)]).T
    cR,_res,_r,_s = np.linalg.lstsq(X1, np.array([fR(z) for z in zs]), rcond=None)
    X2 = np.vstack([1.0/(zs*zs), 1.0/(zs**3)]).T
    cI,_res,_r,_s = np.linalg.lstsq(X2, np.array([fI(z) for z in zs]), rcond=None)
    M = 0.5*cR[0]
    J = +0.5*cI[0]
    return float(M), float(J)

def extract_QP_from_axis_Phi(Phi: Callable[[float,float], complex], zmin=200.0, zmax=400.0) -> Tuple[float,float]:
    """
    On upper axis: Φ ~ (Q+iP)/z. Fit its 1/z coefficient.
    """
    import numpy as np
    zs = np.linspace(zmin, zmax, 16)
    Y = np.array([Phi(0.0,z) for z in zs])
    X = np.vstack([1.0/zs, 1.0/(zs*zs)]).T
    # Fit real and imag separately
    cR,_res,_r,_s = np.linalg.lstsq(X, Y.real, rcond=None)
    cI,_res,_r,_s = np.linalg.lstsq(X, Y.imag, rcond=None)
    Q = cR[0]
    P = cI[0]
    return float(Q), float(P)

def fhp_vacuum_multipoles(E: Callable[[float,float], complex], order:int=2, zmin=80.0, zmax=200.0) -> List[complex]:
    """
    Vacuum FHP on upper axis: ξ = (1 - E)/(1 + E) = sum m_n / z^{n+1}, moments P_n = m_n (vacuum).
    Returns [m0, m1, m2, ...] up to 'order'.
    """
    def xi(z): 
        Ez = E(0.0,z)
        return (1.0 - Ez)/(1.0 + Ez)
    cs = lsq_axis_series(xi, zmin, zmax, order, npts=max(8, 2*(order+1)))
    return cs  # m_n

def generate_kn_asymptotics_data(M, a, Q, P, z_start=10.0, z_end=200.0, n_points=100):
    """
    Generates data for plotting Kerr-Newman asymptotics.
    Prints a CSV to stdout: z, Re(E), Im(E), Re(E_fit), Im(E_fit)
    """
    E, _ = kerr_newman_ernst(KNParams(M=M, a=a, Q=Q, P=P))
    M_fit, J_fit = extract_MJ_from_axis_E(E, zmin=z_end*0.8, zmax=z_end) # Fit on the far end

    print("z,Re_E,Im_E,Re_E_fit,Im_E_fit")
    zs = np.linspace(z_start, z_end, n_points)
    for z in zs:
        Ez = E(0.0, z)
        # Asymptotic fits: Re(E) ~ 1 - 2M/z, Im(E) ~ 2J/z^2
        Re_E_fit = 1.0 - 2.0 * M_fit / z
        Im_E_fit = 2.0 * J_fit / (z**2)
        print(f"{z},{Ez.real},{Ez.imag},{Re_E_fit},{Im_E_fit}")

def generate_ts2_quadrupole_data(M_val: float, a_vals: List[float]):
    """
    Generates data for plotting the Tomimatsu-Sato delta=2 quadrupole moment.
    Prints a CSV to stdout: a_over_M, M2_over_M3_kerr, M2_over_M3_ts2
    """
    import os
    
    print("a_over_M,M2_over_M3_kerr,M2_over_M3_ts2")
    
    repo_root = Path(__file__).resolve().parent.parent
    modpath = repo_root / "scripts" / "ts2_axis_module.py"
    if not modpath.exists():
        raise FileNotFoundError(f"Cannot locate ts2_axis_module.py at {modpath}")

    for a_val in a_vals:
        if M_val == 0: continue
        a_over_M = a_val / M_val
        
        # Set environment variables to control ts2_axis_module.py
        os.environ['TS2_M'] = str(M_val)
        os.environ['TS2_a'] = str(a_val)

        # --- This is the tricky part: we must reload the module ---
        # --- for the new environment variables to take effect. ---
        if "rr_pots" in sys.modules:
            del sys.modules["rr_pots"]  # Unload the previously loaded module
        
        # Run the check
        try:
            results = check_vacuum_module(str(modpath))
            M, J, M2 = results['M'], results['J'], results['M2']
            
            # Kerr prediction
            M2_kerr = -M * (J/M)**2 if M != 0 else 0.0
            
            # Dimensionless quadrupole M2/M^3
            M2_over_M3_kerr = M2_kerr / (M**3) if M != 0 else 0.0
            M2_over_M3_ts2 = M2 / (M**3) if M != 0 else 0.0
            
            print(f"{a_over_M},{M2_over_M3_kerr},{M2_over_M3_ts2}")
            
        except Exception as e:
            print(f"Error processing a={a_val}: {e}", file=sys.stderr)
            continue

# ---------- checks ----------
def check_kn(M,a,Q,P, tol_asym=5e-6, tol_smarr=5e-6):
    E, Phi = kerr_newman_ernst(KNParams(M=M,a=a,Q=Q,P=P))
    # asymptotics
    Mest, Jest = extract_MJ_from_axis_E(E)
    Qest, Pest = extract_QP_from_axis_Phi(Phi)
    # horizons
    rplus = M + math.sqrt(max(0.0, M*M - a*a - (Q*Q+P*P)))
    rminus= M - math.sqrt(max(0.0, M*M - a*a - (Q*Q+P*P)))
    # Smarr (electrovac): M = 2Ω_H J + Φ_H Q + κA/(4π)
    # We evaluate Ω_H and Φ_H from KN closed forms:
    rp = rplus
    a2 = a*a
    Q2P2 = Q*Q + P*P
    OmegaH = a / ( (rp*rp) + a2 )
    PhiH   = Q * rp / ( (rp*rp) + a2 )
    kappa  = (rp - rminus) / ( 2*((rp*rp)+a2) )
    AH     = 4*PI*((rp*rp) + a2)
    SmarrLHS = M
    SmarrRHS = 2*OmegaH*Jest + PhiH*Q + kappa*AH/(4*PI)
    ok_asym = (abs(Mest-M)/max(1.0,abs(M)) < tol_asym and
               abs(Jest-M*a)/max(1.0,abs(M*a)) < tol_asym and
               abs(Qest-Q)/max(1.0,abs(Q) if Q else 1.0) < tol_asym and
               abs(Pest-P)/max(1.0,abs(P) if P else 1.0) < tol_asym)
    ok_smarr = abs(SmarrLHS - SmarrRHS)/max(1.0,abs(SmarrLHS)) < tol_smarr
    return {
        "M_fit":Mest, "J_fit":Jest, "Q_fit":Qest, "P_fit":Pest,
        "r_plus":rplus, "r_minus":rminus,
        "Smarr_LHS":SmarrLHS, "Smarr_RHS":SmarrRHS,
        "ok_asym": int(ok_asym), "ok_smarr": int(ok_smarr)
    }

def load_rr_module(modpath: str):
    spec = importlib.util.spec_from_file_location("rr_pots", modpath)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module from {modpath}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Expect mod.E(rho,z) and mod.Phi(rho,z) (Phi may be absent for vacuum)
    if not hasattr(mod,"E"):
        raise RuntimeError("Module must define E(rho,z)->complex")
    E = getattr(mod,"E")
    Phi = getattr(mod,"Phi", None)
    if Phi is None:
        Phi = lambda rho,z: 0j
    return E, Phi

def check_vacuum_module(modpath: str, tol=1e-6):
    E,_Phi = load_rr_module(modpath)
    m = fhp_vacuum_multipoles(E, order=2)
    M  = m[0].real
    J  = m[1].imag
    M2 = m[2].real
    # Compare with Kerr-like relation (should FAIL for TS2): M2 ?= - M a^2
    # We can form a_eff := J/M, then M2_Kerr_pred = -M a_eff^2
    a_eff = J/M if M!=0 else 0.0
    M2_kerr = - M * a_eff*a_eff
    non_kerr_delta = M2 - M2_kerr
    return {
        "M":M, "J":J, "M2":M2, "M2_Kerr_predict": M2_kerr,
        "nonKerr_delta": non_kerr_delta,
        "is_Kerr_like": int(abs(non_kerr_delta) < 1e-3*max(1.0,abs(M)))
    }

def check_generic_module(modpath: str, electrovac: bool, tol=1e-6):
    E, Phi = load_rr_module(modpath)
    M, J = extract_MJ_from_axis_E(E)
    Q = P = 0.0
    if electrovac:
        Q, P = extract_QP_from_axis_Phi(Phi)
    out = {"M":M,"J":J,"Q":Q,"P":P}
    if not electrovac:
        m = fhp_vacuum_multipoles(E, order=2)
        out.update({"M2": m[2].real})
    return out

# ---------- PDE residuals & RR residue-law checks ----------

def _parse_grid(spec: str):
    """
    Parse grid spec 'rho_max=5,z_max=8,Nr=96,Nz=192,rho_min=0.05' into a dict.
    Defaults: rho_min=0.05, rho_max=6, z_max=12, Nr=96, Nz=192.
    """
    cfg = {"rho_min": 0.05, "rho_max": 6.0, "z_max": 12.0, "Nr": 96, "Nz": 192}
    if not spec:
        return cfg
    for chunk in spec.split(","):
        if not chunk.strip():
            continue
        k,v = chunk.split("=")
        k = k.strip(); v = v.strip()
        if k in ("rho_min","rho_max","z_max"):
            cfg[k] = float(v)
        elif k in ("Nr","Nz"):
            cfg[k] = int(v)
        else:
            raise ValueError(f"Unknown grid key '{k}' in '{spec}'")
    return cfg

def ernst_pde_residuals(E: Callable[[float,float], complex],
                        Phi: Optional[Callable[[float,float], complex]],
                        electrovac: bool,
                        grid_spec: str = "") -> dict:
    """
    Compute Ernst equation residuals on a ρ–z grid (axisymmetric Laplacian).
    Vacuum: Re(E) ∇²E = (∇E)².
    Electrovac: (Re(E)+|Φ|²) ∇²E = (∇E + 2 Φ* ∇Φ)·∇E
                (Re(E)+|Φ|²) ∇²Φ = (∇E + 2 Φ* ∇Φ)·∇Φ
    Returns L2 (ρ-weighted) and Linf norms for each equation.
    """
    import numpy as np

    cfg = _parse_grid(grid_spec)
    rho_min, rho_max = cfg["rho_min"], cfg["rho_max"]
    z_max, Nr, Nz = cfg["z_max"], cfg["Nr"], cfg["Nz"]

    # grid (exclude axis at ρ=0 to avoid 1/ρ singularity)
    rhos = np.linspace(rho_min, rho_max, Nr)
    zs   = np.linspace(-z_max, z_max, Nz)
    dr = rhos[1]-rhos[0]
    dz = zs[1]-zs[0]

    # sample fields
    Egrid = np.empty((Nr,Nz), dtype=np.complex128)
    Pgrid = np.zeros((Nr,Nz), dtype=np.complex128) if electrovac else None
    for i,ρ in enumerate(rhos):
        for j,z in enumerate(zs):
            Egrid[i,j] = E(float(ρ), float(z))
            if electrovac:
                Pgrid[i,j] = Phi(float(ρ), float(z))

    # finite differences (second order central for interior)
    def dd_r(f):
        out = np.zeros_like(f)
        out[1:-1,:] = (f[2:,:] - 2*f[1:-1,:] + f[:-2,:])/(dr*dr)
        # one-sided second-order at boundaries
        out[0,:]  = (2*f[0,:] - 5*f[1,:] + 4*f[2,:] - f[3,:])/(dr*dr)
        out[-1,:] = (2*f[-1,:]- 5*f[-2,:]+ 4*f[-3,:]- f[-4,:])/(dr*dr)
        return out
    def dd_z(f):
        out = np.zeros_like(f)
        out[:,1:-1] = (f[:,2:] - 2*f[:,1:-1] + f[:,:-2])/(dz*dz)
        out[:,0]  = (2*f[:,0] - 5*f[:,1] + 4*f[:,2] - f[:,3])/(dz*dz)
        out[:,-1] = (2*f[:,-1]- 5*f[:,-2]+ 4*f[:,-3]- f[:,-4])/(dz*dz)
        return out
    def d_r(f):
        out = np.zeros_like(f)
        out[1:-1,:] = (f[2:,:] - f[:-2,:])/(2*dr)
        out[0,:]  = (-3*f[0,:] + 4*f[1,:] - f[2,:])/(2*dr)
        out[-1,:] = ( 3*f[-1,:]- 4*f[-2,:]+ f[-3,:])/(2*dr)
        return out
    def d_z(f):
        out = np.zeros_like(f)
        out[:,1:-1] = (f[:,2:] - f[:,:-2])/(2*dz)
        out[:,0]  = (-3*f[:,0] + 4*f[:,1] - f[:,2])/(2*dz)
        out[:,-1] = ( 3*f[:,-1]- 4*f[:,-2]+ f[:,-3])/(2*dz)
        return out

    # components
    Er, Ez = d_r(Egrid), d_z(Egrid)
    E_rr, E_zz = dd_r(Egrid), dd_z(Egrid)
    # axisymmetric Laplacian: ∇² f = f_rr + (1/ρ) f_r + f_zz
    invr = (1.0/rhos).reshape(Nr,1)
    lapE = E_rr + invr*Er + E_zz

    # weight by ρ for L2 over cylindrical measure
    w = rhos.reshape(Nr,1)
    W = np.sum(w) * Nz

    def l2_linf(res):
        # ρ-weighted L2, and Linf
        res_abs2 = (res.real*res.real + res.imag*res.imag)
        L2 = math.sqrt(float(np.sum(w*res_abs2)) / float(np.sum(w)))
        Linf = float(np.max(np.sqrt(res_abs2)))
        return L2, Linf

    out = {}

    if not electrovac:
        # Vacuum: Re(E) ∇²E - (∇E)^2 = 0
        gradE2 = Er*Er + Ez*Ez
        resE = (Egrid.real)*lapE - gradE2
        L2, Linf = l2_linf(resE)
        out.update({"vac_E_L2":L2, "vac_E_Linf":Linf})
        return out

    # Electrovac
    Pr, Pz = d_r(Pgrid), d_z(Pgrid)
    P_rr, P_zz = dd_r(Pgrid), dd_z(Pgrid)
    lapP = P_rr + invr*Pr + P_zz
    f = Egrid.real + (Pgrid.real*Pgrid.real + Pgrid.imag*Pgrid.imag)
    # helper: 𝒢 ≡ ∇E + 2 Φ* ∇Φ
    G_r = Er + 2.0*np.conjugate(Pgrid)*Pr
    G_z = Ez + 2.0*np.conjugate(Pgrid)*Pz
    # Eqns:
    resE = f*lapE - (G_r*Er + G_z*Ez)
    resP = f*lapP - (G_r*Pr + G_z*Pz)
    L2E, LinfE = l2_linf(resE)
    L2P, LinfP = l2_linf(resP)
    out.update({
        "evac_E_L2": L2E, "evac_E_Linf": LinfE,
        "evac_P_L2": L2P, "evac_P_Linf": LinfP
    })
    return out

def schlesinger_residual(res_json_path: str) -> dict:
    """
    Given a JSON file describing residues/poles/sources, check
    sum_{j != k} [α_k, α_j]/(Z_k - Z_j) - κ S_k = 0  for all k,
    returning per-pole Frobenius norms and a global max.
    JSON format (list of objects):
      {
        "Z": [x, y],                 # complex Z_k = x + i y
        "alpha": [[a11,a12],[a21,a22]],  # entries can be 'a+bi' or [re,im]
        "S": [[s11,s12],[s21,s22]],      # optional; default zero
        "kappa": 1.0                     # optional; default 1.0
      }
    """
    import json, numpy as np
    import json

    def to_c(x):
        if isinstance(x, str):
            return complex(x.replace(" ", ""))
        if isinstance(x, (list,tuple)) and len(x)==2:
            return complex(float(x[0]), float(x[1]))
        return complex(x)

    data = json.load(open(res_json_path,"r"))
    # allow either a dict with "poles":[...] or a list
    if isinstance(data, dict) and "poles" in data:
        poles = data["poles"]
        kappa = float(data.get("kappa", 1.0))
    else:
        poles = data
        # allow per-pole kappa; default 1
        kappa = None

    Z = []
    A = []
    S = []
    K = []

    for obj in poles:
        z = obj.get("Z")
        if isinstance(z, (list,tuple)) and len(z)==2:
            zk = complex(float(z[0]), float(z[1]))
        else:
            zk = to_c(z)
        Z.append(zk)

        def mat_to_c(M):
            return np.array([[to_c(M[0][0]), to_c(M[0][1])],
                             [to_c(M[1][0]), to_c(M[1][1])]], dtype=np.complex128)

        A.append(mat_to_c(obj["alpha"]))
        S.append(mat_to_c(obj.get("S", [[0,0],[0,0]])))
        if kappa is None:
            K.append(float(obj.get("kappa", 1.0)))
        else:
            K.append(float(kappa))

    Z = np.array(Z, dtype=np.complex128)
    A = np.stack(A, axis=0)
    S = np.stack(S, axis=0)
    K = np.array(K, dtype=np.float64)

    def comm(X,Y):
        return X@Y - Y@X

    n = len(Z)
    res = np.zeros(n)
    for k in range(n):
        acc = np.zeros((2,2), dtype=np.complex128)
        for j in range(n):
            if j==k: continue
            acc += comm(A[k], A[j])/(Z[k]-Z[j])
        acc -= K[k]*S[k]
        # Frobenius norm
        res[k] = float(np.sqrt(np.sum((acc.real**2 + acc.imag**2))))
    return {
        "per_pole": res.tolist(),
        "max_res": float(res.max() if res.size else 0.0),
        "mean_res": float(res.mean() if res.size else 0.0),
        "n_poles": int(n)
    }

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser(description="Referee checks for RR stationary-axisymmetric Ernst reconstructions")
    sub = ap.add_subparsers(dest="cmd", required=True)

    kn = sub.add_parser("kerr-newman", help="analytic Kerr–Newman checks")
    kn.add_argument("--M", type=float, required=True)
    kn.add_argument("--a", type=float, required=True)
    kn.add_argument("--Q", type=float, required=True)
    kn.add_argument("--P", type=float, default=0.0)
    kn.add_argument("--tol-asym", type=float, default=5e-6, help="relative tolerance for asymptotic fits of M,J,Q,P")
    kn.add_argument("--tol-smarr", type=float, default=5e-6, help="relative tolerance for Smarr relation")

    ts2 = sub.add_parser("ts2", help="vacuum two-pole (TSδ=2) via RR module")
    ts2.add_argument("--module", required=True, help="path to python file exporting E(rho,z)")
    ts2.add_argument("--tol", type=float, default=1e-6)

    gen = sub.add_parser("generic", help="generic RR module (vacuum or electrovac)")
    gen.add_argument("--module", required=True, help="path to python file exporting E(rho,z) and optionally Phi(rho,z)")
    gen.add_argument("--electrovac", action="store_true", help="treat as electrovac (extract Q,P)")

    rr = sub.add_parser("rr-validate", help="PDE residuals + (optional) RR residue-law check")
    rr.add_argument("--module", required=True, help="path to python file exporting E(rho,z) and optionally Phi(rho,z)")
    rr.add_argument("--electrovac", action="store_true", help="treat as electrovac (use Φ)")
    rr.add_argument("--grid", default="", help="grid spec: rho_max=6,z_max=12,Nr=96,Nz=192,rho_min=0.05")
    rr.add_argument("--residues-json", default="", help="optional JSON describing RR poles/residues to check Schlesinger law")
    rr.add_argument("--json-out", default="", help="optional path to write JSON results")

    # Subparser for plotting data
    plot_kn = sub.add_parser("plot-kn-asymptotics", help="generate data for KN asymptotics plot")
    plot_kn.add_argument("--M", type=float, required=True)
    plot_kn.add_argument("--a", type=float, required=True)
    plot_kn.add_argument("--Q", type=float, default=0.0)
    plot_kn.add_argument("--P", type=float, default=0.0)
    plot_kn.add_argument("--z-range", type=str, default="10,200", help="start,end for z-axis")
    plot_kn.add_argument("--n-points", type=int, default=100)
    plot_ts2 = sub.add_parser("plot-ts2-quadrupole", help="generate data for TS-delta=2 vs Kerr quadrupole plot")
    plot_ts2.add_argument("--M", type=float, default=1.0, help="Mass parameter for the scan")
    plot_ts2.add_argument("--a-vals", type=str, default="0.1,0.3,0.5,0.7,0.9,0.99", help="Comma-separated list of 'a' values to scan")
    
    args = ap.parse_args()
    if args.cmd == "kerr-newman":
        r = check_kn(args.M,args.a,args.Q,args.P, tol_asym=args.tol_asym, tol_smarr=args.tol_smarr)
        print("[KN] asymptotics M,J,Q,P (fit):", r["M_fit"], r["J_fit"], r["Q_fit"], r["P_fit"])
        print("[KN] horizons r±:", r["r_plus"], r["r_minus"])
        print("[KN] Smarr: LHS=", r["Smarr_LHS"], "  RHS=", r["Smarr_RHS"], "  ok=", r["ok_smarr"])
        print("[KN] asym: ok=", r["ok_asym"])
        ok = r["ok_asym"] and r["ok_smarr"]
        print("OK =", int(ok))
        sys.exit(0 if ok else 1)

    if args.cmd == "ts2":
        r = check_vacuum_module(args.module, tol=args.tol)
        print("[TS2] M =", r["M"], "  J =", r["J"])
        print("[TS2] M2 =", r["M2"], "  Kerr-pred =", r["M2_Kerr_predict"])
        print("[TS2] non-Kerr delta =", r["nonKerr_delta"])
        ok = (r["is_Kerr_like"] == 0)  # should be non-Kerr
        print("OK (non-Kerr) =", int(ok))
        sys.exit(0 if ok else 1)

    if args.cmd == "generic":
        r = check_generic_module(args.module, electrovac=args.electrovac)
        print("[GEN] ", r)
        sys.exit(0)

    if args.cmd == "rr-validate":
        E, Phi = load_rr_module(args.module)
        # PDE residuals
        res = ernst_pde_residuals(E, Phi if args.electrovac else None, electrovac=bool(args.electrovac), grid_spec=args.grid)
        # Optional Schlesinger residue-law check
        if args.residues_json:
            try:
                law = schlesinger_residual(args.residues_json)
            except Exception as ex:
                law = {"error": str(ex)}
        else:
            law = {}
        out = {"pde": res, "schlesinger": law}
        print("[RR-VALIDATE] pde:", res)
        if law:
            print("[RR-VALIDATE] schlesinger:", law)
        if args.json_out:
            import json
            with open(args.json_out,"w") as f:
                json.dump(out, f, indent=2)
        # Heuristic success flag: PDE residuals small (relative units)
        # We don't enforce a numeric threshold here; this is a reporting tool.
        sys.exit(0)
    
    if args.cmd == "plot-kn-asymptotics":
        z_start, z_end = map(float, args.z_range.split(','))
        generate_kn_asymptotics_data(args.M, args.a, args.Q, args.P, 
                                     z_start=z_start, z_end=z_end, n_points=args.n_points)
        sys.exit(0)
        
    if args.cmd == "plot-ts2-quadrupole":
        a_vals = [float(x) for x in args.a_vals.split(',')]
        generate_ts2_quadrupole_data(args.M, a_vals)
        sys.exit(0)
        
if __name__ == "__main__":
    main()

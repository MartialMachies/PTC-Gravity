#!/usr/bin/env python3
"""
bulk_curvature_orc_enhanced.py
----------------------------------------------
Enhanced version with:
• Sample without replacement
• Depth-stratified analysis
• Convergence studies across multiple depths
• Boundary effect detection
• Improved statistical reporting
"""

import math
import random
import time
from collections import defaultdict
import numpy as np
import networkx as nx
from GraphRicciCurvature.OllivierRicci import OllivierRicci
import matplotlib.pyplot as plt

# =================== PARAMETERS ===================
DEPTHS = [5, 6, 7, 8]  # Multiple depths for convergence analysis
N_EDGES = 10_000       # Sample size per depth
ALPHA = 0.0           # Pure optimal transport
SEED = 42             # Reproducible results
PLOT_RESULTS = True   # Generate convergence plots

# Theoretical constants
EDGE_SCALE_SQ = 16/3  # (√(16/3))²
CONTINUUM_K = -0.0625 # -1/16
RAW_THEORY = -1/3     # -(d-2)/d for d=3

np.random.seed(SEED)
random.seed(SEED)

# =================== GRAPH CONSTRUCTION ===================
def lotus_depth(n):
    """Build depth-n Lotus graph with parent-child + sibling triangles"""
    G = nx.Graph()
    G.add_node((0,))  # Root node
    frontier = [(0,)]
    
    for depth in range(n):
        new_frontier = []
        for parent in frontier:
            # Create three children
            children = [parent + (child_id,) for child_id in (0, 1, 2)]
            
            # Add parent-child edges
            for child in children:
                G.add_edge(parent, child)
            
            # Add sibling triangle
            G.add_edges_from([
                (children[0], children[1]),
                (children[1], children[2]),
                (children[2], children[0])
            ])
            
            new_frontier.extend(children)
        frontier = new_frontier
    
    return G

def extract_skeleton(G):
    """Extract parent-child tree skeleton"""
    skeleton_edges = []
    for u, v in G.edges():
        # Parent-child relation: one node is prefix of the other
        if len(v) == len(u) + 1 and v[:len(u)] == u:
            skeleton_edges.append((u, v))
        elif len(u) == len(v) + 1 and u[:len(v)] == v:
            skeleton_edges.append((v, u))  # Maintain consistent orientation
    
    return nx.Graph(skeleton_edges)

# =================== CURVATURE ANALYSIS ===================
def compute_curvature_by_depth(skeleton, sample_size=None):
    """Compute ORC with depth stratification"""
    # Compute Ollivier-Ricci curvature
    orc = OllivierRicci(skeleton, alpha=ALPHA, method="OTD", verbose="ERROR")
    orc.compute_ricci_curvature()
    
    # Extract curvature values
    κ_raw = {}
    for u, v, d in orc.G.edges(data=True):
        k = d["ricciCurvature"]
        κ_raw[(u, v)] = κ_raw[(v, u)] = k
    
    # Stratify edges by depth (parent depth)
    edges_by_depth = defaultdict(list)
    for u, v in skeleton.edges():
        parent_depth = min(len(u), len(v))
        edges_by_depth[parent_depth].append((u, v))
    
    # Sample edges (without replacement if possible)
    all_edges = list(skeleton.edges())
    if sample_size and len(all_edges) >= sample_size:
        sampled_edges = random.sample(all_edges, sample_size)
    else:
        sampled_edges = all_edges
    
    # Collect results
    results = {
        'raw_values': [κ_raw[edge] for edge in sampled_edges],
        'edges_by_depth': edges_by_depth,
        'total_edges': len(all_edges),
        'sampled_edges': len(sampled_edges)
    }
    
    return results, κ_raw

def analyze_depth_effects(edges_by_depth, κ_raw, max_sample_per_depth=1000):
    """Analyze curvature variation by depth"""
    depth_analysis = {}
    
    for depth, edges in edges_by_depth.items():
        if not edges:
            continue
            
        # Sample from this depth
        sample_edges = random.sample(edges, min(len(edges), max_sample_per_depth))
        values = [κ_raw[edge] for edge in sample_edges]
        
        depth_analysis[depth] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'count': len(sample_edges),
            'total_at_depth': len(edges)
        }
    
    return depth_analysis

# =================== STATISTICAL ANALYSIS ===================
def compute_statistics(values):
    """Compute comprehensive statistics"""
    values = np.array(values)
    n = len(values)
    
    return {
        'mean': np.mean(values),
        'std': np.std(values, ddof=1),
        'sem': np.std(values, ddof=1) / np.sqrt(n),
        'ci_95': 1.96 * np.std(values, ddof=1) / np.sqrt(n),
        'min': np.min(values),
        'max': np.max(values),
        'count': n
    }

def convergence_analysis(depth_results):
    """Analyze convergence across depths"""
    depths = sorted(depth_results.keys())
    means = [depth_results[d]['rescaled_stats']['mean'] for d in depths]
    errors = [depth_results[d]['rescaled_stats']['ci_95'] for d in depths]
    
    # Simple linear fit to check convergence
    log_depths = np.log(depths)
    coeffs = np.polyfit(log_depths, means, 1)
    slope = coeffs[0]
    
    return {
        'depths': depths,
        'means': means,
        'errors': errors,
        'convergence_slope': slope,
        'extrapolated_limit': coeffs[1]  # y-intercept in log-space
    }

# =================== MAIN ANALYSIS ===================
def run_analysis():
    """Run complete curvature analysis"""
    print("Enhanced Bulk Curvature Analysis")
    print("=" * 50)
    
    all_results = {}
    
    for depth in DEPTHS:
        print(f"\nProcessing depth {depth}...")
        start_time = time.time()
        
        # Build graph and extract skeleton
        G_full = lotus_depth(depth)
        skeleton = extract_skeleton(G_full)
        
        # Compute curvature
        results, κ_raw = compute_curvature_by_depth(skeleton, N_EDGES)
        
        # Analyze depth stratification
        depth_effects = analyze_depth_effects(results['edges_by_depth'], κ_raw)
        
        # Compute statistics
        raw_stats = compute_statistics(results['raw_values'])
        rescaled_values = [k / EDGE_SCALE_SQ for k in results['raw_values']]
        rescaled_stats = compute_statistics(rescaled_values)
        
        # Store results
        all_results[depth] = {
            'raw_stats': raw_stats,
            'rescaled_stats': rescaled_stats,
            'depth_effects': depth_effects,
            'graph_info': {
                'total_vertices': G_full.number_of_nodes(),
                'total_edges': results['total_edges'],
                'sampled_edges': results['sampled_edges']
            }
        }
        
        elapsed = time.time() - start_time
        print(f"  Completed in {elapsed:.1f}s")
        
        # Report results for this depth
        print(f"  Graph: {G_full.number_of_nodes()} vertices, {results['total_edges']} skeleton edges")
        print(f"  Raw κ:      {raw_stats['mean']:+.5f} ± {raw_stats['ci_95']:.5f}")
        print(f"  Rescaled κ: {rescaled_stats['mean']:+.5f} ± {rescaled_stats['ci_95']:.5f}")
        print(f"  Deviation:  {abs(rescaled_stats['mean'] - CONTINUUM_K)/abs(CONTINUUM_K)*100:.2f}%")
    
    return all_results

def print_summary(all_results):
    """Print comprehensive summary"""
    print("\n" + "=" * 60)
    print("COMPREHENSIVE SUMMARY")
    print("=" * 60)
    
    # Convergence analysis
    conv = convergence_analysis(all_results)
    
    print(f"\nTheoretical Predictions:")
    print(f"  Raw κ (3-regular tree):  {RAW_THEORY:.5f}")
    print(f"  Continuum κ:             {CONTINUUM_K:.5f}")
    print(f"  Scale factor:            {EDGE_SCALE_SQ:.5f}")
    
    print(f"\nConvergence Analysis:")
    print(f"  Convergence slope:       {conv['convergence_slope']:.6f}")
    print(f"  Extrapolated limit:      {conv['extrapolated_limit']:.5f}")
    
    print(f"\nDepth-by-Depth Results:")
    print(f"{'Depth':<8} {'Raw κ':<12} {'Rescaled κ':<12} {'Deviation':<10} {'Vertices':<10}")
    print("-" * 60)
    
    for depth in sorted(all_results.keys()):
        r = all_results[depth]
        raw_mean = r['raw_stats']['mean']
        resc_mean = r['rescaled_stats']['mean']
        resc_err = r['rescaled_stats']['ci_95']
        deviation = abs(resc_mean - CONTINUUM_K) / abs(CONTINUUM_K) * 100
        vertices = r['graph_info']['total_vertices']
        
        print(f"{depth:<8} {raw_mean:+.5f}    {resc_mean:+.5f}±{resc_err:.4f}  {deviation:>6.2f}%    {vertices:<10}")
    
    # Best result
    best_depth = max(all_results.keys())
    best_result = all_results[best_depth]
    best_dev = abs(best_result['rescaled_stats']['mean'] - CONTINUUM_K) / abs(CONTINUUM_K) * 100
    
    print(f"\nBest Result (Depth {best_depth}):")
    print(f"  κ = {best_result['rescaled_stats']['mean']:.5f} ± {best_result['rescaled_stats']['ci_95']:.5f}")
    print(f"  Deviation: {best_dev:.3f}% from continuum prediction")
    
    # Depth stratification analysis
    print(f"\nDepth Stratification (Depth {best_depth}):")
    depth_effects = best_result['depth_effects']
    for d in sorted(depth_effects.keys()):
        if d < max(depth_effects.keys()):  # Skip deepest layer (boundary effects)
            stats = depth_effects[d]
            print(f"  Layer {d}: κ = {stats['mean']:+.5f} ± {stats['std']:.5f} ({stats['count']} edges)")

# =================== PLOTTING ===================
def generate_figure_1(all_results):
    """
    Generate the three-panel Figure 1 for Paper C, combining
    bulk curvature convergence with the boundary fit methodology checks.
    """

    from math import pi 
    
    if not PLOT_RESULTS:
        print("\nPlotting disabled.")
        return
    
    try:
        fig = plt.figure(figsize=(12, 4))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1])

        # --- Panel (a): Bulk Curvature Convergence ---
        ax1 = fig.add_subplot(gs[0])
        conv = convergence_analysis(all_results)
        
        ax1.errorbar(conv['depths'], conv['means'], yerr=conv['errors'], 
                     marker='o', capsize=5, capthick=1.5, color='C0', label='Simulation Results')
        ax1.axhline(CONTINUUM_K, color='red', linestyle='--', 
                    label=f'Analytic Prediction ({CONTINUUM_K})')
        
        ax1.set_xlabel('Graph Depth')
        ax1.set_ylabel(r'Rescaled Curvature $\langle \kappa \rangle / \ell_P^{-2}$')
        ax1.set_title('(a) Bulk Curvature Convergence', loc='left', weight='bold')
        ax1.legend()
        ax1.grid(True, linestyle=':', alpha=0.6)
        ax1.set_xticks(conv['depths'])

        # --- Panel (b): Central Charge Fit Methodology ---
        ax2 = fig.add_subplot(gs[1])
        c_true, e_bulk = 6.0, -0.25
        L_vals = np.array([20, 24, 28, 32, 40, 48, 56])
        E0_syn = e_bulk * L_vals - (pi * c_true) / (6 * L_vals) + np.random.normal(scale=1e-3, size=L_vals.size)
        
        M_fit = np.column_stack([L_vals, 1/L_vals])
        A_fit, B_fit = np.linalg.lstsq(M_fit, E0_syn, rcond=None)[0]
        c_fit = -6 * B_fit / pi
        
        L_fine = np.linspace(min(L_vals), max(L_vals), 100)
        E0_fit_curve = A_fit * L_fine + B_fit / L_fine
        
        ax2.plot(L_vals, E0_syn, 'o', label='Synthetic Data')
        ax2.plot(L_fine, E0_fit_curve, '-', color='C1', label=f'Fit (c = {c_fit:.2f})')
        
        ax2.set_xlabel('Boundary Size $L$')
        ax2.set_ylabel('Ground State Energy $E_0$')
        ax2.set_title('(b) Central Charge Fit', loc='left', weight='bold')
        ax2.legend()
        ax2.grid(True, linestyle=':', alpha=0.6)

        # --- Panel (c): Curvature Radius Fit Methodology ---
        ax3 = fig.add_subplot(gs[2])
        R_true = 4.0
        Npairs = 2000
        rng = np.random.default_rng(SEED) # Use same seed for reproducibility
        
        p = rng.uniform(-1, 1, size=(Npairs, 2))
        z_pts = rng.uniform(0.2, 1.0, size=(Npairs, 1))
        pts = np.hstack([p, z_pts])
        pts_q = pts[rng.permutation(Npairs)]
        
        r2 = np.sum((pts - pts_q)**2, axis=1)
        z1, z2 = pts[:,2], pts_q[:,2]
        arg = 1 + r2 / (2 * z1 * z2)
        d_syn = R_true * np.arccosh(arg)
        
        def mse(R):
            d_pred = R * np.arccosh(arg)
            return np.mean((d_syn - d_pred)**2)
            
        R_scan = np.linspace(2.0, 6.0, 401)
        err = np.array([mse(R) for R in R_scan])
        R_fit = R_scan[np.argmin(err)]
        
        ax3.plot(R_scan, err, lw=2, color='C2')
        ax3.axvline(R_fit, color='red', ls='--', label=f'Fit (R = {R_fit:.2f} $\ell_P$)')
        
        ax3.set_xlabel(r'Curvature Radius $R / \ell_P$')
        ax3.set_ylabel('Mean Squared Error')
        ax3.set_title('(c) Curvature Radius Fit', loc='left', weight='bold')
        ax3.legend()
        ax3.grid(True, linestyle=':', alpha=0.6)

        # --- Final Touches ---
        plt.tight_layout(pad=1.5)
        filename = 'Figure_1_Validation.png'
        plt.savefig(filename, dpi=150)
        print(f"\nFigure 1 saved to '{filename}'")
        
    except (ImportError, NameError):
        print("\nMatplotlib not available or other error - skipping plots")

# =================== EXECUTION ===================
if __name__ == "__main__":
    # Run analysis
    results = run_analysis()
    
    # Print summary
    print_summary(results)
    
    # Generate Figure 1
    generate_figure_1(results)
    
    print(f"\nAnalysis complete!")
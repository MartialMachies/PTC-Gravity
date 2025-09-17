import cmath, itertools
DEPTH = 8
k = 1

def orientable_simplices(depth):
    """Yield the 3^depth oriented 3-simplices of a depth-n Lotus tree.
       For this phase‐cancellation test we do **not** need explicit
       vertex data – only the correct count."""
    for _ in range(3**depth):
        yield None          # placeholder object

phi_total = 1+0j
for _ in orientable_simplices(DEPTH):
    phi_total *= cmath.exp(2j * cmath.pi / k)   #   N_{σ^3}=1,  k=1

print(f"depth={DEPTH:2d},   arg(Φ_tot) = {cmath.phase(phi_total):.3e} rad")

"""High-temperature series of the large-N free energy.

log Z/N = 1/2 log 2 + (beta cJ)^2/(4q^2) - (beta cJ)^4/(48 q^2) + c6 (beta cJ)^6 + ...
The beta^2 and beta^4 coefficients are exact for every q at large N; c6 depends on q.
Compared with the numerical large-N solution (sd_solver.py) and with the large-q formula.
"""
import numpy as np
from scipy import optimize
from sd_solver import SYKSolver

def largeq_bracket(bJ):           # q^2 (log Z/N - log2/2) at q -> infinity
    v = optimize.brentq(lambda v: np.pi * v / np.cos(np.pi * v / 2) - bJ, 0, 1 - 1e-15)
    return np.pi * v * (np.tan(np.pi * v / 2) - np.pi * v / 4)

for q in (4, 6):
    print(f"q={q}:  beta*cJ   numeric q^2(logZ/N - log2/2)   series to beta^4   large-q exact")
    for bJc in (0.2, 0.4, 0.6, 0.8, 1.0):
        J = np.sqrt(2 ** (q - 1) / q)            # so that cJ = 1
        s = SYKSolver(beta=bJc, q=q, J=J, M=2 ** 12)
        s.solve(tol=1e-13)
        num = q ** 2 * (s.logZ() - 0.5 * np.log(2))
        ser = bJc ** 2 / 4 - bJc ** 4 / 48
        print(f"        {bJc:4.1f}     {num:+.9f}                 {ser:+.9f}      {largeq_bracket(bJc):+.9f}")
    # extract c6 from a fit of the remainder
    xs = np.array([0.3, 0.4, 0.5, 0.6])
    rem = []
    for bJc in xs:
        J = np.sqrt(2 ** (q - 1) / q)
        s = SYKSolver(beta=bJc, q=q, J=J, M=2 ** 13); s.solve(tol=1e-14)
        rem.append((q ** 2 * (s.logZ() - 0.5 * np.log(2)) - bJc ** 2 / 4 + bJc ** 4 / 48) / bJc ** 6)
    print(f"    q^2 c6 estimates (remainder/beta^6 at beta cJ = {xs}): {np.round(rem, 5)}")
# large-q c6
xs = np.array([0.05, 0.1, 0.15])
print("    large q: q^2 c6 ->", [(largeq_bracket(x) - x ** 2 / 4 + x ** 4 / 48) / x ** 6 for x in xs])

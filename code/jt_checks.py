"""Symbolic checks for the chapter 'JT gravity in detail' (sympy)."""
import sympy as sp

def ricci_scalar(g, X):
    n = len(X); gi = g.inv()
    Gam = [[[sum(gi[a, d] * (sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d]))
                 for d in range(n)) / 2 for c in range(n)] for b in range(n)] for a in range(n)]
    def Ric(b, c):
        return sum(sp.diff(Gam[a][b][c], X[a]) - sp.diff(Gam[a][b][a], X[c])
                   + sum(Gam[a][a][d] * Gam[d][b][c] - Gam[a][c][d] * Gam[d][b][a] for d in range(n))
                   for a in range(n))
    return sp.simplify(sum(gi[b, c] * Ric(b, c) for b in range(n) for c in range(n))), Gam

# (a) curvature of g_2 + Phi^2 dOmega^2
t, r, th, ph = sp.symbols('t r theta phi')
w = sp.Function('w')(t, r); P = sp.Function('Phi')(t, r)
g4 = sp.diag(-sp.exp(2 * w), sp.exp(2 * w), P ** 2, P ** 2 * sp.sin(th) ** 2)
R4, _ = ricci_scalar(g4, [t, r, th, ph])
g2 = sp.diag(-sp.exp(2 * w), sp.exp(2 * w))
R2, _ = ricci_scalar(g2, [t, r])
box = sp.exp(-2 * w) * (-sp.diff(P, t, 2) + sp.diff(P, r, 2))          # conformal gauge
grad2 = sp.exp(-2 * w) * (-sp.diff(P, t) ** 2 + sp.diff(P, r) ** 2)
print("(a) R4 - [R2 + 2/Phi^2 - 4 box Phi/Phi - 2 (dPhi)^2/Phi^2] =",
      sp.simplify(R4 - (R2 + 2 / P ** 2 - 4 * box / P - 2 * grad2 / P ** 2)))

# (b) Kruskal black hole of JT
xp, xm, A, B, C = sp.symbols('x_p x_m A B C')
X = [xp, xm]
g = sp.Matrix([[0, -2 / (1 + xp * xm) ** 2], [-2 / (1 + xp * xm) ** 2, 0]])
R, Gam = ricci_scalar(g, X)
print("(b) Ricci scalar of -4dx+dx-/(1+x+x-)^2:", R)
phi = (A * (1 - xp * xm) + B * xp + C * xm) / (1 + xp * xm)
gi = g.inv()
def cov2(f, a, b):
    return sp.diff(f, X[a], X[b]) - sum(Gam[c][a][b] * sp.diff(f, X[c]) for c in range(2))
boxphi = sum(gi[a, b] * cov2(phi, a, b) for a in range(2) for b in range(2))
eqs = [sp.simplify(cov2(phi, a, b) - g[a, b] * boxphi + g[a, b] * phi) for a in range(2) for b in range(2)]
print("    dilaton equations for the 3-parameter family:", eqs)
# horizon value: stationary point of phi
sol = sp.solve([sp.diff(phi, xp), sp.diff(phi, xm)], [xp, xm], dict=True)
vals = set(sp.simplify(phi.subs(s) ** 2 - (A ** 2 + B * C)) for s in sol)
print("    phi^2 at stationary points minus (A^2+BC):", vals)

# (c) shock: jump that vanishes on x+=x0 and its d/dx+ discontinuity
x0, dA = sp.symbols('x_0 DeltaA')
dphi = dA * (x0 - xp) * (1 / x0 + xm) / (1 + xp * xm)
print("(c) jump at x+=x0:", sp.simplify(dphi.subs(xp, x0)),
      "; d/dx+ at x0:", sp.simplify(sp.diff(dphi, xp).subs(xp, x0)))
Ap, Bp, Cp = 1 + dA, -dA / x0, dA * x0
print("    new phi_h^2 (phi_h=1):", sp.expand(Ap ** 2 + Bp * Cp))

# (d) extrinsic curvature of z = eps t'(u)
u, eps = sp.symbols('u epsilon', positive=True)
T = sp.Function('t')(u)
zc = eps * sp.diff(T, u)
tp, zp = sp.diff(T, u), sp.diff(zc, u)
K = (tp * (tp ** 2 + zp ** 2 + zc * sp.diff(zc, u, 2)) - zc * zp * sp.diff(T, u, 2)) / (tp ** 2 + zp ** 2) ** sp.Rational(3, 2)
sch = sp.diff(T, u, 3) / tp - sp.Rational(3, 2) * (sp.diff(T, u, 2) / tp) ** 2
a1, a2, a3 = sp.symbols('a1 a2 a3', positive=True)   # derivatives of t; t' > 0
sub = {sp.diff(T, u, 3): a3, sp.diff(T, u, 2): a2, sp.diff(T, u): a1}
diff_ = (sp.series(K, eps, 0, 4).removeO() - 1 - eps ** 2 * sch).subs(sub)
print("(d) K - 1 - eps^2 Sch = O(eps^4):", sp.simplify(diff_))

# (e) Dirac equation in Poincare AdS2: near-boundary exponents
z, m, nu = sp.symbols('z m nu')
# with psi = z^{1/2} chi, the Dirac operator reduces to (z sigma^z d_z - m) chi + boundary-derivative terms;
# leading behaviour chi ~ z^{nu}: sigma^z eigenvalue s = +-1 gives s nu = m
print("(e) chi ~ z^nu with (s*nu - m) = 0 -> psi ~ z^{1/2 +- m}; Delta = 1/2 + |m|")

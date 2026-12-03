"""Finite element model of the thermoelastic example (FEniCS).

Design domain [0, Lx] x [0, Ly] (2 x 1); the material is the set of triangles of the mesh.
  thermal  -div(k grad T) = 0 in the material, T = 0 on the bottom edge (heat sink), a total heat Q on the material
           part of the top edge (uniform flux Q / L_top), adiabatic elsewhere
  elastic  plane stress, clamped left and right walls, a total downward force F on a strip at the bottom center,
           one-way coupling through the thermal strain alpha T I
  objectives  Cs = integral of sigma(eps(u)) : eps(u)   (structural compliance)
              Ct = integral of q T over the top edge       (thermal compliance)
A design is feasible when its contact lengths with the walls, the load strip and the top edge reach given minima.
"""
from dolfin import *
import numpy as np

set_log_level(40)

# dimensionless default parameters (E=1, k=1, F=1; Q = q*Lx, q=0.25 is the uniform heat flux of the paper)
THERMO_DEFAULTS = dict(
    E=1.0, nu=0.3, k=1.0, alpha=1.0, F=1.0, q=0.25,
    Lx=2.0, Ly=1.0, strip_frac=0.02, vf_max=0.5, penalty=10.0,
    min_wall=0.1, min_top=0.1, min_strip=0.5,
)


def _facet_markers(mesh, Lx, Ly, strip_half, tol=1e-8):
    """Boundary facet markers: 1 left wall, 2 right wall, 3 bottom edge, 4 top edge, 5 bottom load strip (a subset of 3, numbered separately)."""
    markers = MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
    xm = Lx / 2.0

    class Left(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[0], 0.0, tol)

    class Right(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[0], Lx, tol)

    class Bottom(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[1], 0.0, tol)

    class Top(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[1], Ly, tol)

    class Strip(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and near(x[1], 0.0, tol) and (xm - strip_half - tol) <= x[0] <= (xm + strip_half + tol)

    Left().mark(markers, 1)
    Right().mark(markers, 2)
    Bottom().mark(markers, 3)
    Top().mark(markers, 4)
    Strip().mark(markers, 5)  # strip facets are re-marked from 3 to 5: whole bottom edge = ds(3)+ds(5)
    return markers, Bottom()


def thermo_fit(mesh, solver="lu", return_fields=False, **kw):
    """Returns dict(Cs, Ct, Cs_raw, Ct_raw, vf, solved, reason, contact=...)."""
    p = dict(THERMO_DEFAULTS)
    p.update(kw)
    E, nu, k, alpha, F, q = p["E"], p["nu"], p["k"], p["alpha"], p["F"], p["q"]
    Lx, Ly = p["Lx"], p["Ly"]
    strip_half = p["strip_frac"] * Lx
    Q_total = q * Lx
    out = dict(Cs=99999.0, Ct=99999.0, Cs_raw=None, Ct_raw=None, vf=None, solved=False, reason="")

    area = assemble(Constant(1.0) * dx(domain=mesh))
    vf = area / (Lx * Ly)
    out["vf"] = vf
    markers, bottom_sd = _facet_markers(mesh, Lx, Ly, strip_half)
    ds = Measure("ds", domain=mesh, subdomain_data=markers)
    L_left = assemble(Constant(1.0) * ds(1))
    L_right = assemble(Constant(1.0) * ds(2))
    L_top = assemble(Constant(1.0) * ds(4))
    L_strip = assemble(Constant(1.0) * ds(5))
    L_bottom = assemble(Constant(1.0) * (ds(3) + ds(5)))
    out["contact"] = dict(left=L_left, right=L_right, top=L_top, strip=L_strip, bottom=L_bottom)
    # feasibility gate: the boundary conditions must be carried by enough material (unit: absolute length)
    if L_left < p["min_wall"] or L_right < p["min_wall"]:
        out["reason"] = f"wall contact too small (L={L_left:.3f}, R={L_right:.3f})"
        return out
    if L_strip < p["min_strip"] * 2 * strip_half:
        out["reason"] = f"load strip contact too small ({L_strip:.4f})"
        return out
    if L_top < p["min_top"]:
        out["reason"] = f"top contact too small ({L_top:.3f})"
        return out

    # ---------------- heat conduction ----------------
    VT = FunctionSpace(mesh, "CG", 1)
    T_, v_ = TrialFunction(VT), TestFunction(VT)
    aT = Constant(k) * dot(grad(T_), grad(v_)) * dx
    q_n = Q_total / L_top
    LT = Constant(q_n) * v_ * ds(4)
    bcT = DirichletBC(VT, Constant(0.0), bottom_sd)  # the whole bottom edge (load strip included) is the heat sink
    if len(bcT.get_boundary_values()) == 0:
        out["reason"] = "no heat-sink dofs on bottom edge"
        return out
    T = Function(VT)
    AT = assemble(aT)
    bT = assemble(LT)
    bcT.apply(AT, bT)
    _solve(AT, T.vector(), bT, solver)
    Tv = T.vector().get_local()
    if not np.all(np.isfinite(Tv)):
        out["reason"] = "thermal solve non-finite"
        return out
    Ct = assemble(Constant(q_n) * T * ds(4))

    # ---------------- thermoelasticity (one-way coupling) ----------------
    V = VectorFunctionSpace(mesh, "CG", 1)
    u_, w_ = TrialFunction(V), TestFunction(V)
    mu = E / (2.0 * (1.0 + nu))
    lmbda = E * nu / ((1.0 + nu) * (1.0 - nu))  # plane-stress equivalent lambda

    def eps(v):
        return sym(grad(v))

    def sigma(e):
        return lmbda * tr(e) * Identity(2) + 2.0 * mu * e

    a = inner(sigma(eps(u_)), eps(w_)) * dx
    # thermal load: ∫ (C:eps_th):eps(w) dx, eps_th = alpha*T*I -> C:eps_th = E*alpha*T/(1-nu) I (plane stress)
    coeff_th = E * alpha / (1.0 - nu)
    traction = Constant((0.0, -F / L_strip))
    L = inner(Constant(coeff_th) * T * Identity(2), eps(w_)) * dx + inner(traction, w_) * ds(5)
    bcs = [DirichletBC(V, Constant((0.0, 0.0)), markers, 1), DirichletBC(V, Constant((0.0, 0.0)), markers, 2)]
    if any(len(bc.get_boundary_values()) == 0 for bc in bcs):
        out["reason"] = "no clamped dofs on a wall"
        return out
    A = assemble(a)
    b = assemble(L)
    for bc in bcs:
        bc.apply(A, b)
    u = Function(V)
    _solve(A, u.vector(), b, solver)
    uv = u.vector().get_local()
    if not np.all(np.isfinite(uv)):
        out["reason"] = "elastic solve non-finite"
        return out
    Cs = assemble(inner(sigma(eps(u)), eps(u)) * dx)
    # diagnostics: purely mechanical mean compliance F*u_y (strip) and the share of the thermal load
    Cs_mech = -assemble(inner(traction, u) * ds(5))

    aug = 1.0
    if vf > p["vf_max"]:
        aug = 1.0 + p["penalty"] * (vf - p["vf_max"])
    if not (np.isfinite(Cs) and np.isfinite(Ct)) or Cs <= 0 or Ct <= 0:
        out["reason"] = f"non-positive/finite objectives (Cs={Cs}, Ct={Ct})"
        return out
    out.update(Cs=float(Cs) * aug, Ct=float(Ct) * aug, Cs_raw=float(Cs), Ct_raw=float(Ct),
               Fu=float(Cs_mech), aug=aug, T_max=float(Tv.max()), q_n=q_n, solved=True)
    if return_fields:
        out["T"] = T
        out["u"] = u
    return out


def _solve(A, x, b, solver):
    if solver == "lu":
        LUSolver(A, "default").solve(x, b)
    else:
        solve(A, x, b, "cg", "ilu")

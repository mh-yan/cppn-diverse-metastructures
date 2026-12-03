"""Periodic homogenization of the unit cell with FEniCS: effective elasticity tensor, Young's modulus and Poisson's ratio."""
from __future__ import print_function
from dolfin import *
import numpy as np
import scipy as sp

# from mshr import *
set_log_level(40)


class PeriodicBoundary(SubDomain):
    def __init__(self, vertices, tolerance=DOLFIN_EPS):
        """vertices stores the coordinates of the 4 unit cell corners"""
        SubDomain.__init__(self, tolerance)
        self.tol = tolerance
        self.vv = vertices
        self.a1 = self.vv[1, :] - self.vv[0, :]  # first vector generating periodicity
        self.a2 = self.vv[3, :] - self.vv[0, :]  # second vector generating periodicity
        # check if UC vertices form indeed a parallelogram
        assert np.linalg.norm(self.vv[2, :] - self.vv[3, :] - self.a1) <= self.tol
        assert np.linalg.norm(self.vv[2, :] - self.vv[1, :] - self.a2) <= self.tol

    def inside(self, x, on_boundary):
        # return True if on left or bottom boundary AND NOT on one of the
        # bottom-right or top-left vertices

        is_inside = bool(
            (
                near(x[0], self.vv[0, 0] + x[1] * self.a2[0] / self.vv[3, 1], self.tol)
                or near(
                    x[1], self.vv[0, 1] + x[0] * self.a1[1] / self.vv[1, 0], self.tol
                )
            )
            and (
                not (
                    (
                        near(x[0], self.vv[1, 0], self.tol)
                        and near(x[1], self.vv[1, 1], self.tol)
                    )
                    or (
                        near(x[0], self.vv[3, 0], self.tol)
                        and near(x[1], self.vv[3, 1], self.tol)
                    )
                )
            )
            and on_boundary
        )
        return is_inside

    def map(self, x, y):
        if near(x[0], self.vv[2, 0], self.tol) and near(
            x[1], self.vv[2, 1], self.tol
        ):  # if on top-right corner
            y[0] = x[0] - (self.a1[0] + self.a2[0])
            y[1] = x[1] - (self.a1[1] + self.a2[1])
        elif near(
            x[0], self.vv[1, 0] + x[1] * self.a2[0] / self.vv[2, 1], self.tol
        ):  # if on right boundary
            y[0] = x[0] - self.a1[0]
            y[1] = x[1] - self.a1[1]
        else:  # should be on top boundary
            y[0] = x[0] - self.a2[0]
            y[1] = x[1] - self.a2[1]

def get_boundary_length(mesh):
    """Compute the boundary length of the mesh"""
    # create a MeshFunction to mark the mesh boundary
    boundary_parts = MeshFunction("size_t", mesh, mesh.topology().dim() - 1)
    boundary_parts.set_all(0)

    # define the boundary region
    class Boundary(SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary

    boundary = Boundary()
    boundary.mark(boundary_parts, 1)

    # compute the boundary length
    boundary_length = assemble(Constant(1.0) * ds(domain=mesh, subdomain_data=boundary_parts))
    
    return boundary_length

def getfit(mesh, pcdtype, tradeoff, solver="cg", area=None, boundary_length=None):
    # solver: linear solver, default cg (original behavior). Body-fitted mmg meshes may contain flat elements with angles of a few degrees, where unpreconditioned CG on P2
    # does not converge; use "lu" for a direct solve (small systems of a few thousand dofs: similar speed, insensitive to the condition number)
    # area / boundary_length: passed in when the caller already computed them from the mesh arrays (equivalent to assemble(1*dx), assemble(1*ds)), saving two assemblies
    vol = 1

    if pcdtype == "parallel":
        vertices = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.5, sqrt(3.0) / 2.0], [0.5, sqrt(3.0) / 2.0]]
        )
        vol = 0.5 * sqrt(3.0)
    else:
        vertices = np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1]])
    subdomains = MeshFunction("size_t", mesh, 1)
    Em = 50e3
    num = 0.2
    Er = 1
    nur = 0.49
    if tradeoff.startswith("tensor"):
        pass
    material_parameters = [(Er, nur)]
    nphases = len(material_parameters)

    def eps(v):
        return sym(grad(v))

    def sigma(v, i, Eps):
        E, nu = material_parameters[i]
        lmbda = E * nu / (1 + nu) / (1 - 2 * nu)
        mu = E / 2 / (1 + nu)
        lmbda = 2 * mu * lmbda / (lmbda + 2 * mu)
        return lmbda * tr(eps(v) + Eps) * Identity(2) + 2 * mu * (eps(v) + Eps)

    Ve = VectorElement("CG", mesh.ufl_cell(), 2)
    Re = VectorElement("R", mesh.ufl_cell(), 0)
    pb = PeriodicBoundary(vertices, tolerance=1e-10)
    W = FunctionSpace(
        mesh,
        MixedElement([Ve, Re]),
        constrained_domain=pb,
    )
    if solver == "cg":
        V = FunctionSpace(mesh, Ve)  # kept from the original path (unused); not built on the lu path, to save time

    v_, lamb_ = TestFunctions(W)
    dv, dlamb = TrialFunctions(W)
    w = Function(W)
    dx = Measure("dx")(subdomain_data=subdomains)

    Eps = Constant(((0, 0), (0, 0)))
    F = sum([inner(sigma(dv, i, Eps), eps(v_)) * dx(i) for i in range(nphases)])
    a, L = lhs(F), rhs(F)
    a += dot(lamb_, dv) * dx + dot(dlamb, v_) * dx

    def macro_strain(i):
        """returns the macroscopic strain for the 3 elementary load cases"""
        Eps_Voigt = np.zeros((3,))
        Eps_Voigt[i] = 1
        return np.array(
            [[Eps_Voigt[0], Eps_Voigt[2] / 2.0], [Eps_Voigt[2] / 2.0, Eps_Voigt[1]]]
        )

    def stress2Voigt(s):
        return as_vector([s[0, 0], s[1, 1], s[0, 1]])

    Chom = np.zeros((3, 3))
    one = Constant(1.0)
    if area is None:
        area = assemble(one * dx(domain=mesh))
    if boundary_length is None:
        boundary_length = get_boundary_length(mesh)
    lu = None
    if solver != "cg":
        # the stiffness matrix a does not depend on the macroscopic strain Eps (Eps only enters the right-hand side L): assemble and factorize once, swap the right-hand side for each of the three load cases;
        # PETSc reuses the factorization automatically when the same LUSolver object solves repeatedly.
        # the mean stress ∫sigma_k dx is a linear functional of the solution v plus the constant ∫sigma_k(Eps) dx = area*sigma_k(Eps):
        # pre-assemble 3 linear forms and take one dot product per load case, instead of 3 scalar functional assemblies per case (mathematically equivalent)
        try:
            A = assemble(a)
            lu = LUSolver(A, "default" if solver == "lu" else solver)
            def sigma_lin(vv, i):
                # the purely linear part of sigma without the constant term Eps (UFL cannot assemble forms of mixed degree)
                E_i, nu_i = material_parameters[i]
                lmbda_i = E_i * nu_i / (1 + nu_i) / (1 - 2 * nu_i)
                mu_i = E_i / 2 / (1 + nu_i)
                lmbda_i = 2 * mu_i * lmbda_i / (lmbda_i + 2 * mu_i)
                return lmbda_i * tr(eps(vv)) * Identity(2) + 2 * mu_i * eps(vv)

            stress_vecs = [
                assemble(sum([stress2Voigt(sigma_lin(v_, i))[k] * dx(i) for i in range(nphases)]))
                for k in range(3)
            ]
            E0, nu0 = material_parameters[0]
            lmbda0 = E0 * nu0 / (1 + nu0) / (1 - 2 * nu0)
            mu0 = E0 / 2 / (1 + nu0)
            lmbda0 = 2 * mu0 * lmbda0 / (lmbda0 + 2 * mu0)
        except Exception as e:
            print("[fem] solve failed: design treated as infeasible")
            random_number1 = np.random.uniform(2, 3)
            random_number2 = np.random.uniform(2, 3)
            return random_number1, random_number2, area, boundary_length, False
    for j, case in enumerate(["Exx", "Eyy", "Exy"]):
        # print("Solving {} case...".format(case))
        Eps_np = macro_strain(j)
        Eps.assign(Constant(Eps_np))
        try:
            if lu is None:
                solve(a == L, w, [], solver_parameters={"linear_solver": solver})
            else:
                lu.solve(w.vector(), assemble(L))
                # on a singular system (e.g. a nearly detached part) LU does not report non-convergence like CG but silently returns inf/NaN;
                # treat it as a failed solve, otherwise the NaN raises an exception later in inv(Chom) and kills the whole evolution
                if not np.all(np.isfinite(w.vector().get_local())):
                    raise RuntimeError("LU solution contains inf/NaN")
        except Exception as e:
            print("[fem] solve failed: design treated as infeasible")
            random_number1 = np.random.uniform(2, 3)
            random_number2 = np.random.uniform(2, 3)
            return random_number1, random_number2,area,boundary_length,False
        Sigma = np.zeros((3,))
        if lu is None:
            (v, lamb) = split(w)
            for k in range(3):
                Sigma[k] = (
                    assemble(
                        sum(
                            [
                                stress2Voigt(sigma(v, i, Eps))[k] * dx(i)
                                for i in range(nphases)
                            ]
                        )
                    )
                    / vol
                )
        else:
            sigE = lmbda0 * np.trace(Eps_np) * np.eye(2) + 2 * mu0 * Eps_np
            const = np.array([sigE[0, 0], sigE[1, 1], sigE[0, 1]]) * area
            wv = w.vector()
            for k in range(3):
                Sigma[k] = (stress_vecs[k].inner(wv) + const[k]) / vol
        Chom[j, :] = Sigma

    if not np.all(np.isfinite(Chom)):
        print("[fem] homogenized tensor contains inf/NaN: design treated as infeasible")
        return np.random.uniform(2, 3), np.random.uniform(2, 3), area, boundary_length, False
    if tradeoff == "Max:E-Min:nu":
        try:
            Chom = sp.linalg.inv(Chom)
        except Exception as e:  # singular (zero stiffness in some direction)
            print("[fem] homogenized tensor is singular: design treated as infeasible")
            return np.random.uniform(2, 3), np.random.uniform(2, 3), area, boundary_length, False
        nueff = -0.5 * (
            Chom[1, 0] / Chom[0, 0] + Chom[0, 1] / Chom[1, 1]
        )  # Poisson ratio
        Eeff = 0.5 * (1 / Chom[0, 0] + 1 / Chom[1, 1])  # Avg young mod

    elif tradeoff == "Max:E-Max:nu":
        Chom = sp.linalg.inv(Chom)
        nueff = 0.5 * (
            Chom[1, 0] / Chom[0, 0] + Chom[0, 1] / Chom[1, 1]
        )  # Poisson ratio
        Eeff = -0.5 * (1 / Chom[0, 0] + 1 / Chom[1, 1])  # Avg young mod
    elif tradeoff == "tensor1down":
        Eeff = -Chom[0, 0]
        nueff = Chom[0, 1] / Chom[0, 0]
    elif tradeoff == "tensor1up":
        Eeff = -Chom[0, 0]
        nueff = -Chom[0, 1] / Chom[0, 0]
    elif tradeoff == "tensor1leftdown":
        Eeff = Chom[0, 0]
        nueff = Chom[0, 1] / Chom[0, 0]
    elif tradeoff == "tensor1leftup":
        Eeff = Chom[0, 0]
        nueff = -Chom[0, 1] / Chom[0, 0]
    elif tradeoff == "tensor2down":
        Eeff = -Chom[0, 0]
        nueff = Chom[1, 1]
    elif tradeoff == "tensor2up":
        Eeff = -Chom[0, 0]
        nueff = -Chom[1, 1]
    elif tradeoff == "tensor2leftdown":
        Eeff = Chom[0, 0]
        nueff = Chom[1, 1]
    elif tradeoff == "tensor2leftup":
        Eeff = Chom[0, 0]
        nueff = -Chom[1, 1]
    elif tradeoff == "tensor3down":
        Eeff = -Chom[0, 0]
        nueff = Chom[2, 2]
    elif tradeoff == "tensor3up":
        Eeff = -Chom[0, 0]
        nueff = -Chom[2, 2]
    elif tradeoff == "tensor3leftdown":
        Eeff = Chom[0, 0]
        nueff = Chom[2, 2]
    elif tradeoff == "tensor3leftup":
        Eeff = Chom[0, 0]
        nueff = -Chom[2, 2]
    elif tradeoff == "shear_normalright":
        Eeff = -Chom[0, 2]
        nueff = Chom[0, 1]
    elif tradeoff == "shear_normalleft":
        Eeff = Chom[0, 2]
        nueff = Chom[0, 1]
    elif tradeoff == "shear_bulk":
        Eeff = -0.5 * (Chom[0, 0] + Chom[1, 1] + 2 * Chom[0, 1])
        nueff = Chom[2, 2]
    elif tradeoff == "shear_bulkup":
        Eeff = -0.5 * (Chom[0, 0] + Chom[1, 1] + 2 * Chom[0, 1])
        nueff = -Chom[2, 2]

    return Eeff, nueff,area, boundary_length, True

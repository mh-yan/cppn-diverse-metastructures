"""Vectorized Q4 pixel finite element solution of the thermoelastic problem (the low-fidelity model).

Solves the same boundary value problem as thermoelastic/fem.py (mmg2d + FEniCS, the reference) on a structured Q4 grid
with an ersatz void material, and returns the objectives, the feasibility gates and the field channels used by the
residual CNN.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

SYM = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
           options=dict(SymmetricMode=True))


def _solve_spd(A, b):
    """SuperLU in symmetric mode: ~2x faster than the default spsolve on these
    SPD systems (verified identical to 1e-13 relative)."""
    return spl.splu(A, **SYM).solve(b)


DEF = dict(E=1.0, nu=0.3, k=1.0, alpha=1.0, F=1.0, q=0.25, Lx=2.0, Ly=1.0,
           strip_frac=0.02, vf_max=0.5, penalty=10.0,
           min_wall=0.1, min_top=0.1, min_strip=0.5)


# ---------------------------------------------------------------- element matrices
def _q4_matrices(nu):
    """Return (KE 8x8 elastic for E=1 plane stress, KT 4x4 conduction for k=1,
    MTH 8x4 thermal-load operator per unit h and unit coeff_th).

    All are computed for a unit square; in 2D KE and KT are h-independent and
    MTH scales linearly with h.  Node order: (0,0),(1,0),(1,1),(0,1).
    """
    g = 1.0 / np.sqrt(3.0)
    gps = [(-g, -g), (g, -g), (g, g), (-g, g)]
    D = (1.0 / (1.0 - nu ** 2)) * np.array([[1.0, nu, 0.0],
                                            [nu, 1.0, 0.0],
                                            [0.0, 0.0, (1.0 - nu) / 2.0]])
    KE = np.zeros((8, 8))
    KT = np.zeros((4, 4))
    MTH = np.zeros((8, 4))
    for xi, eta in gps:
        # shape functions on [-1,1]^2, node order matches above
        N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                             (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                              [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
        # unit square [0,1]^2 -> J = 0.5 I, detJ = 0.25, dN/dx = 2 * dN/dxi
        dNdx = 2.0 * dN
        detJ = 0.25
        B = np.zeros((3, 8))
        B[0, 0::2] = dNdx[0]
        B[1, 1::2] = dNdx[1]
        B[2, 0::2] = dNdx[1]
        B[2, 1::2] = dNdx[0]
        KE += B.T @ D @ B * detJ
        KT += dNdx.T @ dNdx * detJ
        # thermal load: int coeff_th * T * (B^T [1,1,0]) ; T = N.Te
        MTH += np.outer(B.T @ np.array([1.0, 1.0, 0.0]), N) * detJ
    return KE, KT, MTH


class PixelFEM:
    """Pre-computes everything design independent for a given raster size."""

    def __init__(self, ny, nx, Lx=2.0, Ly=1.0, nu=0.3, rho_min=1e-6, rule="linear", half=False):
        """half=True: symmetric half-domain solver. Input is the right half-domain mask (including the symmetry column at x = Lx_full/2, i.e. mask[:, nx_full//2:]),
        x = 0 is the symmetry plane (u_x = 0, adiabatic), the right wall is clamped; Cs / Ct / contact lengths are scaled ×2 back to the full domain by symmetry.
        Full- and half-domain results agree to solver precision (verified in a separate validation test), at about 1/2 the cost."""
        self.ny, self.nx = ny, nx           # NODE counts
        self.nely, self.nelx = ny - 1, nx - 1
        self.half = bool(half)
        self.Lx_full = Lx                   # physical full-domain width (the strip and the total heat are defined by it)
        Lx = Lx / 2.0 if self.half else Lx  # width covered by this grid
        self.Lx, self.Ly = Lx, Ly
        self.h = Lx / (nx - 1)
        assert abs(Ly / (ny - 1) - self.h) < 1e-12, "non-square pixels"
        self.nu = nu
        self.rho_min = rho_min
        self.rule = rule
        KE, KT, MTH = _q4_matrices(nu)
        self.KE, self.KT, self.MTH = KE, KT, MTH * self.h

        # node numbering: n = i*nx + j  (i = row = y index, j = col = x index)
        i, j = np.meshgrid(np.arange(self.nely), np.arange(self.nelx), indexing="ij")
        n0 = (i * nx + j).ravel()
        self.edof_n = np.stack([n0, n0 + 1, n0 + 1 + nx, n0 + nx], axis=1)   # (ne,4)
        ne = self.edof_n.shape[0]
        self.ne = ne
        self.edof_u = np.empty((ne, 8), dtype=np.int64)
        self.edof_u[:, 0::2] = 2 * self.edof_n
        self.edof_u[:, 1::2] = 2 * self.edof_n + 1
        self.iT = np.repeat(self.edof_n, 4, axis=1).ravel()
        self.jT = np.tile(self.edof_n, (1, 4)).ravel()
        self.iK = np.repeat(self.edof_u, 8, axis=1).ravel()
        self.jK = np.tile(self.edof_u, (1, 8)).ravel()
        self.KTf = KT.ravel()
        self.KEf = KE.ravel()

        self.nn = ny * nx
        # ---- Dirichlet sets
        bottom = np.arange(nx)                       # i = 0  -> y = 0
        self.fixT = bottom
        left = np.arange(ny) * nx
        right = left + (nx - 1)
        if self.half:                       # symmetry plane: constrain u_x only; right wall clamped
            self.fixU = np.concatenate([2 * right, 2 * right + 1, 2 * left])
        else:
            wall = np.concatenate([left, right])
            self.fixU = np.concatenate([2 * wall, 2 * wall + 1])
        self.freeT = np.setdiff1d(np.arange(self.nn), self.fixT)
        self.freeU = np.setdiff1d(np.arange(2 * self.nn), self.fixU)

        # ---- top row elements (for the heat flux) and bottom strip elements
        self.top_elems = np.arange(ne).reshape(self.nely, self.nelx)[-1]     # i = nely-1
        self.top_nodes_lo = self.edof_n[self.top_elems, 3]   # node (i+1, j)   -> top-left
        self.top_nodes_hi = self.edof_n[self.top_elems, 2]   # node (i+1, j+1) -> top-right
        self.bot_elems = np.arange(ne).reshape(self.nely, self.nelx)[0]
        self.bot_nodes_lo = self.edof_n[self.bot_elems, 0]
        self.bot_nodes_hi = self.edof_n[self.bot_elems, 1]
        xs_e = (np.arange(self.nelx) + 0.5) * self.h        # element centre x
        if self.half:                       # the strip is centered on the symmetry plane x = 0; the half-domain takes only [0, strip_half]
            self.strip_mask_e = xs_e <= DEF["strip_frac"] * self.Lx_full + 1e-12
        else:
            self.strip_mask_e = np.abs(xs_e - Lx / 2.0) <= DEF["strip_frac"] * Lx + 1e-12
        # wall-contact element rows
        self.left_elem_col = np.arange(ne).reshape(self.nely, self.nelx)[:, 0]
        self.right_elem_col = np.arange(ne).reshape(self.nely, self.nelx)[:, -1]
        self.left_nodes_lo = self.edof_n[self.left_elem_col, 0]   # (i,0)
        self.left_nodes_hi = self.edof_n[self.left_elem_col, 3]   # (i+1,0)
        self.right_nodes_lo = self.edof_n[self.right_elem_col, 1]
        self.right_nodes_hi = self.edof_n[self.right_elem_col, 2]

    # ------------------------------------------------------------ helpers
    def density(self, mask):
        m = np.asarray(mask, bool).ravel().astype(np.float64)
        r = m[self.edof_n].mean(axis=1)
        if self.rule == "binary":
            r = (r >= 0.5).astype(np.float64)
        elif self.rule == "majority":       # >=2 of 4 nodes, ties -> solid
            r = (r >= 0.5).astype(np.float64)
        return r

    def _edge_frac(self, m, lo, hi):
        """Material fraction of a boundary edge (2 nodes) -> 0, 0.5 or 1."""
        return 0.5 * (m[lo] + m[hi])

    @staticmethod
    def _edge_load(fr):
        """Consistent nodal weights (w_lo, w_hi) for a unit uniform load over the
        material part of an edge of unit length, given nodal indicators.
        full edge -> (1/2, 1/2); half edge next to lo -> (3/8, 1/8)."""
        return fr, fr  # placeholder, replaced by _edge_load2

    # ------------------------------------------------------------ main solve
    def solve(self, mask, return_fields=False, **kw):
        p = dict(DEF)
        p.update(kw)
        E, nu, k, alpha, F, q = p["E"], p["nu"], p["k"], p["alpha"], p["F"], p["q"]
        Lx, Ly, h = self.Lx, self.Ly, self.h
        strip_half = p["strip_frac"] * self.Lx_full
        Q_total = q * self.Lx_full
        sc = 2.0 if self.half else 1.0      # half-domain → full-domain scaling
        out = dict(Cs=99999.0, Ct=99999.0, solved=False, reason="")

        m = np.asarray(mask, bool).ravel().astype(np.float64)
        rho = self.density(mask)
        out["vf"] = float(rho.sum() * h * h / (Lx * Ly))

        # ---- boundary contact lengths (mid-point interface convention); half-domain: top edge/strip ×2, left wall = right wall
        f_top = self._edge_frac(m, self.top_nodes_lo, self.top_nodes_hi)
        f_bot = self._edge_frac(m, self.bot_nodes_lo, self.bot_nodes_hi)
        f_left = self._edge_frac(m, self.left_nodes_lo, self.left_nodes_hi)
        f_right = self._edge_frac(m, self.right_nodes_lo, self.right_nodes_hi)
        L_top = float(f_top.sum() * h) * sc
        L_right = float(f_right.sum() * h)
        L_left = L_right if self.half else float(f_left.sum() * h)
        L_strip = float(f_bot[self.strip_mask_e].sum() * h) * sc
        out["contact"] = dict(left=L_left, right=L_right, top=L_top, strip=L_strip)
        if L_left < p["min_wall"] or L_right < p["min_wall"]:
            out["reason"] = f"wall contact too small (L={L_left:.3f}, R={L_right:.3f})"
            return out
        if L_strip < p["min_strip"] * 2 * strip_half:
            out["reason"] = f"load strip contact too small ({L_strip:.4f})"
            return out
        if L_top < p["min_top"]:
            out["reason"] = f"top contact too small ({L_top:.3f})"
            return out

        # ---------------- thermal ----------------
        ke = k * (self.rho_min + rho * (1.0 - self.rho_min))
        data = (self.KTf[None, :] * ke[:, None]).ravel()
        KT = sp.coo_matrix((data, (self.iT, self.jT)), shape=(self.nn, self.nn)).tocsr()
        q_n = Q_total / L_top
        bT = np.zeros(self.nn)
        # consistent load over the material portion of each top edge
        mlo, mhi = m[self.top_nodes_lo], m[self.top_nodes_hi]
        both = (mlo > 0) & (mhi > 0)
        onlylo = (mlo > 0) & (mhi == 0)
        onlyhi = (mhi > 0) & (mlo == 0)
        np.add.at(bT, self.top_nodes_lo[both], q_n * h * 0.5)
        np.add.at(bT, self.top_nodes_hi[both], q_n * h * 0.5)
        np.add.at(bT, self.top_nodes_lo[onlylo], q_n * h * 0.375)
        np.add.at(bT, self.top_nodes_hi[onlylo], q_n * h * 0.125)
        np.add.at(bT, self.top_nodes_hi[onlyhi], q_n * h * 0.375)
        np.add.at(bT, self.top_nodes_lo[onlyhi], q_n * h * 0.125)

        fT = self.freeT
        KTff = KT[fT][:, fT].tocsc()
        Tf = _solve_spd(KTff, bT[fT])
        if not np.all(np.isfinite(Tf)):
            out["reason"] = "thermal solve non-finite"
            return out
        T = np.zeros(self.nn)
        T[fT] = Tf
        Ct = float(bT @ T)

        # ---------------- elastic ----------------
        Ee = E * (self.rho_min + rho * (1.0 - self.rho_min))
        dataK = (self.KEf[None, :] * Ee[:, None]).ravel()
        K = sp.coo_matrix((dataK, (self.iK, self.jK)),
                          shape=(2 * self.nn, 2 * self.nn)).tocsr()
        # thermal body load
        coeff_th = Ee * alpha / (1.0 - nu)
        Te = T[self.edof_n]                                  # (ne,4)
        fe = coeff_th[:, None] * (Te @ self.MTH.T)           # (ne,8)
        b = np.zeros(2 * self.nn)
        np.add.at(b, self.edof_u.ravel(), fe.ravel())
        # traction on the material part of the bottom strip
        trac = F / L_strip
        se = self.bot_elems[self.strip_mask_e]
        slo, shi = self.bot_nodes_lo[self.strip_mask_e], self.bot_nodes_hi[self.strip_mask_e]
        mlo, mhi = m[slo], m[shi]
        both = (mlo > 0) & (mhi > 0)
        onlylo = (mlo > 0) & (mhi == 0)
        onlyhi = (mhi > 0) & (mlo == 0)
        np.add.at(b, 2 * slo[both] + 1, -trac * h * 0.5)
        np.add.at(b, 2 * shi[both] + 1, -trac * h * 0.5)
        np.add.at(b, 2 * slo[onlylo] + 1, -trac * h * 0.375)
        np.add.at(b, 2 * shi[onlylo] + 1, -trac * h * 0.125)
        np.add.at(b, 2 * shi[onlyhi] + 1, -trac * h * 0.375)
        np.add.at(b, 2 * slo[onlyhi] + 1, -trac * h * 0.125)

        fU = self.freeU
        Kff = K[fU][:, fU].tocsc()
        uf = _solve_spd(Kff, b[fU])
        if not np.all(np.isfinite(uf)):
            out["reason"] = "elastic solve non-finite"
            return out
        Cs = float(uf @ (Kff @ uf)) * sc
        Ct = Ct * sc

        aug = 1.0
        if out["vf"] > p["vf_max"]:
            aug = 1.0 + p["penalty"] * (out["vf"] - p["vf_max"])
        out.update(Cs=Cs * aug, Ct=Ct * aug, Cs_raw=Cs, Ct_raw=Ct, aug=aug,
                   q_n=q_n, T_max=float(T.max()), solved=True)
        if return_fields:
            u = np.zeros(2 * self.nn)
            u[fU] = uf
            out["T"] = T.reshape(self.ny, self.nx)
            out["u"] = u.reshape(self.ny, self.nx, 2)
            ue = u[self.edof_u]
            out["cdens"] = (Ee * np.einsum("ij,jk,ik->i", ue, self.KE, ue)).reshape(self.nely, self.nelx)
            out["rho"] = rho.reshape(self.nely, self.nelx)
        return out

"""Body-fitted meshes with mmg2d (MESHER=mmg2d).

The decoded CPPN field on the background grid gives the level-set function phi (material: phi < 0). Its zero crossings
are inserted on the domain boundary (on opposite edges as the union of both sides, so that periodic pairing holds),
the boundary is kept fixed and mmg2d -ls remeshes the interior; the material triangles (ref 3) form the dolfin mesh.
The mmg2d executable is MMG2D_BIN, else <repository>/bin/mmg2d_O3 (scripts/setup.sh), else mmg2d_O3 on PATH.
"""
import bisect
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

MMG_REF_MATERIAL = 3
MMG_REF_VOID = 2
_EDGE_TOL = 1e-9


class MmgMeshError(Exception):
    """mmg2d call or parse failure (missing executable, timeout, nonzero exit, malformed output).
    "No material triangles because phi has a single sign" is not an error; mmg_level_set_mesh then simply returns None."""


def default_mmg_bin():
    env = os.environ.get("MMG2D_BIN", "").strip()
    if env:
        return env
    here = os.path.join(                     # <repository>/bin/mmg2d_O3, built by scripts/setup.sh
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "bin", "mmg2d_O3"
    )
    if os.path.isfile(here):
        return here
    return shutil.which("mmg2d_O3") or "/tmp/mmg2d_O3"


# ---------------------------------------------------------------- background mesh
def background_from_pcd(simple_pcd, Tri):
    """[-1,1]^2 point cloud of point_xy + triangles of triangulation -> [0,1]^2 background mesh."""
    verts = (np.asarray(simple_pcd, dtype=np.float64) + 1.0) / 2.0
    # domain extent from the rounded maximum of each axis (unit square -> 1.0; x of the 2x1 thermoelastic domain -> 2.0), unit-square case unchanged byte for byte
    for a in (0, 1):
        ext = float(np.round(verts[:, a].max(), 6))
        verts[np.isclose(verts[:, a], 0.0, atol=_EDGE_TOL), a] = 0.0
        verts[np.isclose(verts[:, a], ext, atol=_EDGE_TOL), a] = ext
    tris = np.asarray(Tri, dtype=np.int64)
    return verts, tris


def domain_extent(verts):
    """(Lx, Ly) of the rectangular domain [0,Lx]x[0,Ly] of the background/material mesh."""
    return tuple(float(np.round(verts[:, a].max(), 6)) for a in (0, 1))


def grid_shape(verts):
    """(rows ny, columns nx) of the background point cloud (point_xy runs along x first, then along y)."""
    nx = len(np.unique(np.round(verts[:, 0], 9)))
    return len(verts) // nx, nx


def grid_spacing(verts):
    xs = np.unique(np.round(verts[:, 0], 12))
    return float(np.min(np.diff(xs)))


def edge_nodes(verts, axis, value):
    """Indices of the vertices on the domain edge {verts[:,axis]==value}, sorted by the coordinate along the edge."""
    idx = np.nonzero(np.isclose(verts[:, axis], value, atol=_EDGE_TOL))[0]
    return idx[np.argsort(verts[idx, 1 - axis])]


def edge_crossings_snap(verts, phi, axis, value, tol):
    """Like edge_crossings, but a crossing closer than tol to a node is not returned; instead phi of that node is set to 0 in place
    (the isoline then passes through the node; condition_phi later pushes it to a tiny material-side value). This gives "near-node" crossings
    a definite geometry on this edge (rather than dropping them and letting mmg cut the boundary on its own), and inserts no vertex that makes
    a background triangle too flat. Returns the coordinates of the crossings to insert."""
    idx = edge_nodes(verts, axis, value)
    t = verts[idx, 1 - axis]
    v = phi[idx].copy()  # test every segment with the original values, so snapping (set to 0) on one segment cannot affect crossing detection on the next
    out = []
    for k in range(len(idx) - 1):
        va, vb = v[k], v[k + 1]
        if abs(va) < 1e-12 or abs(vb) < 1e-12 or (va < 0.0) == (vb < 0.0):
            continue
        c = t[k] + (t[k + 1] - t[k]) * va / (va - vb)
        if c - t[k] < tol:
            phi[idx[k]] = 0.0
        elif t[k + 1] - c < tol:
            phi[idx[k + 1]] = 0.0
        else:
            out.append(c)
    return np.array(out, dtype=np.float64)


def snap_interior_nodes(verts, tris, phi, phi_orig, snap_frac):
    """On interior background edges, set phi of an endpoint to 0 when the isoline crossing is closer than snap_frac*edge length to it (the isoline then passes through
    the node). Otherwise mmg cuts at 0.03~0.05h from the node and keeps the original node, producing needle elements with three nearly collinear points,
    and does not collapse such short edges (on real CPPN fields about 1/3 of the individuals fail the quality gate because of this). All tests use the original phi.
    Returns the indices of the nodes set to 0."""
    tris = np.asarray(tris)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    va, vb = phi_orig[e[:, 0]], phi_orig[e[:, 1]]
    sign_change = (np.abs(va) > 1e-12) & (np.abs(vb) > 1e-12) & ((va < 0) != (vb < 0))
    e, va, vb = e[sign_change], va[sign_change], vb[sign_change]
    s = va / (va - vb)  # crossing parameter, 0 at end a
    near_a = e[s < snap_frac, 0]
    near_b = e[s > 1.0 - snap_frac, 1]
    zero = np.unique(np.concatenate([near_a, near_b]))
    phi[zero] = 0.0
    return zero


def merge_crossings(sets, node_coords, tol):
    """Union of the crossings on opposite edges; points closer than tol to a background node are dropped (the node is used directly, avoiding needle elements);
    of points closer than tol to each other only the first is kept. The result is identical for left and right (or bottom and top) -> periodic pairing holds point by point."""
    u = np.sort(np.concatenate([np.asarray(s, dtype=np.float64) for s in sets]))
    node_coords = np.asarray(node_coords, dtype=np.float64)
    kept = []
    for c in u:
        if np.min(np.abs(node_coords - c)) < tol:
            continue
        if kept and c - kept[-1] < tol:
            continue
        kept.append(float(c))
    return np.array(kept, dtype=np.float64)


def insert_boundary_points(verts, tris, phi, edge_points, phi_interp=None):
    """Insert the points of edge_points = [(axis, value, coords), ...] on the corresponding domain edges, splitting the unique triangle that owns
    the boundary segment (orientation preserved); phi is interpolated linearly along the edge (|phi|<1e-12 set to zero).
    phi_interp: field used for interpolation (default phi). Snapping sets node phi to 0; interpolating with it would bias the value of another
    crossing on the same segment (when the crossings on both sides of a 1h-wide hinge share a node, the material region collapses to a point), so the caller passes
    the original, unsnapped phi for interpolation.
    Returns (verts2, tris2, phi2, boundary_lists), boundary_lists[(axis,value)] = vertex indices sorted along the edge."""
    V = [list(map(float, p)) for p in verts]
    P = [float(p) for p in phi]
    Ps = [float(p) for p in (phi if phi_interp is None else phi_interp)]
    T = [list(map(int, t)) for t in tris]
    # boundary segment -> its unique owner triangle (edges of multiplicity 1), table built once vectorized and updated incrementally after each insertion
    ta = np.asarray(tris, dtype=np.int64)
    e = np.sort(np.concatenate([ta[:, [0, 1]], ta[:, [1, 2]], ta[:, [2, 0]]]), axis=1)
    tri_id = np.tile(np.arange(len(ta)), 3)
    eu, first_idx, cnt = np.unique(e, axis=0, return_index=True, return_counts=True)
    owner = {(int(x), int(y)): int(tri_id[i]) for (x, y), i, c in zip(eu, first_idx, cnt) if c == 1}
    boundary_lists = {}
    for axis, value, coords in edge_points:
        lst = list(map(int, edge_nodes(np.asarray(verts), axis, value)))
        tvals = [V[i][1 - axis] for i in lst]
        for c in sorted(float(x) for x in coords):
            j = bisect.bisect_left(tvals, c)
            if j <= 0 or j >= len(tvals):
                continue
            if abs(tvals[j] - c) < 1e-12 or abs(tvals[j - 1] - c) < 1e-12:
                continue
            a, b = lst[j - 1], lst[j]
            k = owner.pop((min(a, b), max(a, b)), None)
            if k is None:
                raise MmgMeshError(f"boundary segment ({a},{b}) has no unique owner triangle")
            t = T[k]
            cidx = [x for x in t if x not in (a, b)][0]
            if (t.index(b) - t.index(a)) % 3 == 1:
                first, second = a, b
            else:
                first, second = b, a
            new = len(V)
            pt = [0.0, 0.0]
            pt[axis] = float(value)
            pt[1 - axis] = c
            V.append(pt)
            ta, tb = tvals[j - 1], tvals[j]
            val = Ps[a] + (Ps[b] - Ps[a]) * (c - ta) / (tb - ta)
            Ps.append(val)
            P.append(0.0 if abs(val) < 1e-12 else val)
            T[k] = [first, new, cidx]
            T.append([new, second, cidx])
            k2 = len(T) - 1
            owner[(min(first, new), max(first, new))] = k
            owner[(min(new, second), max(new, second))] = k2
            # a triangle at a domain corner owns two boundary segments: after the split, segment (second, cidx) belongs to the new triangle k2
            key2 = (min(second, cidx), max(second, cidx))
            if owner.get(key2) == k:
                owner[key2] = k2
            lst.insert(j, new)
            tvals.insert(j, c)
        boundary_lists[(axis, value)] = lst
    return (
        np.array(V, dtype=np.float64),
        np.array(T, dtype=np.int64),
        np.array(P, dtype=np.float64),
        boundary_lists,
    )


def required_from_lists(boundary_lists):
    edges = []
    verts = set()
    for lst in boundary_lists.values():
        verts.update(lst)
        edges.extend(zip(lst[:-1], lst[1:]))
    return np.array(edges, dtype=np.int64), np.array(sorted(verts), dtype=np.int64)


# ---------------------------------------------------------------- MEDIT read/write
def write_medit_mesh(path, verts, tris, required_edges=None, required_verts=None):
    nv, nt = verts.shape[0], tris.shape[0]
    with open(path, "w") as f:
        f.write("MeshVersionFormatted 2\nDimension 2\nVertices\n%d\n" % nv)
        np.savetxt(
            f, np.column_stack([verts, np.zeros(nv, dtype=np.int64)]),
            fmt="%.10f %.10f %d",
        )
        f.write("Triangles\n%d\n" % nt)
        np.savetxt(
            f, np.column_stack([tris + 1, np.zeros(nt, dtype=np.int64)]),
            fmt="%d %d %d %d",
        )
        if required_verts is not None and len(required_verts) > 0:
            f.write("RequiredVertices\n%d\n" % len(required_verts))
            np.savetxt(f, np.asarray(required_verts, dtype=np.int64) + 1, fmt="%d")
        if required_edges is not None and len(required_edges) > 0:
            e1 = np.asarray(required_edges, dtype=np.int64) + 1
            ne = e1.shape[0]
            f.write("Edges\n%d\n" % ne)
            np.savetxt(f, np.column_stack([e1, np.zeros(ne, dtype=np.int64)]), fmt="%d %d %d")
            f.write("RequiredEdges\n%d\n" % ne)
            np.savetxt(f, np.arange(1, ne + 1, dtype=np.int64), fmt="%d")
        f.write("End\n")


def write_medit_sol(path, values):
    with open(path, "w") as f:
        f.write("MeshVersionFormatted 2\nDimension 2\nSolAtVertices\n%d\n1 1\n" % len(values))
        np.savetxt(f, np.asarray(values, dtype=np.float64), fmt="%.10f")
        f.write("End\n")


def read_medit_mesh(path):
    """Returns (verts (N,2), tris (M,3) 0-based, tri_ref (M,)); unknown sections are skipped token by token."""
    with open(path) as f:
        toks = f.read().split()
    i, n_tok, dim = 0, len(toks), 2
    verts = tris = tri_ref = None
    while i < n_tok:
        tok = toks[i]
        if tok == "Dimension":
            dim = int(toks[i + 1])
            i += 2
        elif tok == "Vertices":
            n = int(toks[i + 1])
            i += 2
            block = np.array(toks[i:i + n * (dim + 1)], dtype=np.float64).reshape(n, dim + 1)
            verts = block[:, :dim]
            i += n * (dim + 1)
        elif tok == "Triangles":
            n = int(toks[i + 1])
            i += 2
            block = np.array(toks[i:i + n * 4], dtype=np.float64).reshape(n, 4).astype(np.int64)
            tris = block[:, :3] - 1
            tri_ref = block[:, 3]
            i += n * 4
        elif tok == "End":
            break
        else:
            i += 1
    return verts, tris, tri_ref


# ---------------------------------------------------------------- mmg calls
def run_mmg2d(verts, tris, phi, required_edges, required_verts, hausd, hmin, hmax,
              mmg_bin=None, timeout=30.0, verbose=0, extra_args=None):
    mmg_bin = mmg_bin or default_mmg_bin()
    if extra_args is None:
        # the -ls pass keeps the defaults (corner detection on); in a parameter sweep, -nr in this pass gave 0.1 degree elements on thin-hinge cases
        extra_args = os.environ.get("MMG_EXTRA_ARGS", "").split()
    base_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    workdir = tempfile.mkdtemp(prefix="cppn_mmg_", dir=base_dir)
    try:
        in_mesh = os.path.join(workdir, "in.mesh")
        in_sol = os.path.join(workdir, "in.sol")
        out_mesh = os.path.join(workdir, "out.mesh")
        write_medit_mesh(in_mesh, verts, tris, required_edges, required_verts)
        write_medit_sol(in_sol, phi)
        args = [
            mmg_bin, "-ls", "-sol", in_sol,
            "-hausd", str(hausd), "-hmin", str(hmin), "-hmax", str(hmax),
            "-v", str(verbose), *extra_args, in_mesh, out_mesh,
        ]
        try:
            proc = subprocess.run(args, cwd=workdir, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as e:
            raise MmgMeshError(f"mmg2d not available: {mmg_bin!r} ({e})")
        except subprocess.TimeoutExpired:
            raise MmgMeshError(f"mmg2d timed out ({timeout}s)")
        if proc.returncode != 0:
            raise MmgMeshError(f"mmg2d exit code {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
        overts, otris, orefs = read_medit_mesh(out_mesh)
        if overts is None or otris is None:
            raise MmgMeshError("mmg2d output lacks Vertices/Triangles")
        if len(otris) and (otris.min() < 0 or otris.max() >= len(overts)):
            raise MmgMeshError(
                f"mmg2d(ls) output triangles reference vertices out of range: idx range [{int(otris.min())},{int(otris.max())}], number of vertices {len(overts)}"
            )
        refs = set(np.unique(orefs).tolist())
        if not refs <= {MMG_REF_VOID, MMG_REF_MATERIAL}:
            raise MmgMeshError(f"mmg2d output refs outside {{2,3}}: {sorted(refs)}")
        return overts, otris, orefs, proc.stdout
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def optimize_material_mesh(verts, tris, pin_coords, hausd, hmin, hmax, extra_args=("-nr",),
                           mmg_bin=None, timeout=30.0):
    """Second mmg pass: pure mesh optimization of the material submesh cut by -ls, treated as an ordinary domain (no level set). The isoline is now the true
    domain boundary, so mmg can collapse/move small edges within the hausd tolerance and clear needle elements (in the -ls pass the interface points seem to be protected,
    leaving flat triangles of 0~2 degrees). pin_coords: coordinates of the vertices on the domain boundary (x/y=0/1), passed as RequiredVertices;
    the domain boundary segments between them are passed as RequiredEdges, so periodic pairing stays unchanged point by point.
    Returns (verts, tris)."""
    from scipy.spatial import cKDTree

    mmg_bin = mmg_bin or default_mmg_bin()
    verts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    pin_coords = np.asarray(pin_coords, dtype=np.float64)
    d, idx = cKDTree(verts).query(pin_coords)
    req_v = np.unique(idx[d <= 1e-9])
    # domain boundary segments: boundary edges (multiplicity 1) of the submesh with both ends on the same domain edge
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    e_u, cnt = np.unique(e, axis=0, return_counts=True)
    bnd = e_u[cnt == 1]
    on_line = np.zeros(len(bnd), dtype=bool)
    ext = domain_extent(verts)
    for axis in (0, 1):
        for value in (0.0, ext[axis]):
            on_line |= np.isclose(verts[bnd[:, 0], axis], value, atol=_EDGE_TOL) & np.isclose(
                verts[bnd[:, 1], axis], value, atol=_EDGE_TOL
            )
    req_e = bnd[on_line]
    base_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    workdir = tempfile.mkdtemp(prefix="cppn_mmgopt_", dir=base_dir)
    try:
        in_mesh = os.path.join(workdir, "in.mesh")
        out_mesh = os.path.join(workdir, "out.mesh")
        write_medit_mesh(in_mesh, verts, tris, req_e, req_v)
        args = [mmg_bin, "-hausd", str(hausd), "-hmin", str(hmin), "-hmax", str(hmax),
                "-v", "0", *extra_args, in_mesh, out_mesh]
        try:
            proc = subprocess.run(args, cwd=workdir, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise MmgMeshError(f"mmg2d(optimize) timed out ({timeout}s)")
        if proc.returncode != 0:
            raise MmgMeshError(f"mmg2d(optimize) exit code {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
        overts, otris, _ = read_medit_mesh(out_mesh)
        if overts is None or otris is None:
            raise MmgMeshError("mmg2d(optimize) output lacks Vertices/Triangles")
        if len(otris) and (otris.min() < 0 or otris.max() >= len(overts)):
            raise MmgMeshError(
                f"mmg2d(optimize) output triangles reference vertices out of range: idx range [{int(otris.min())},{int(otris.max())}], number of vertices {len(overts)}"
            )
        dq, _ = cKDTree(overts).query(pin_coords)
        lost = int(np.sum((d <= 1e-9) & (dq > 1e-9)))
        if lost:
            raise MmgMeshError(f"mmg2d(optimize) lost {lost} Required vertices on the domain boundary")
        return overts, otris
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _tri_min_angles(verts, tris):
    P = np.asarray(verts, dtype=np.float64)[np.asarray(tris)]
    angs = []
    for k in range(3):
        p0, p1, p2 = P[:, k, :], P[:, (k + 1) % 3, :], P[:, (k + 2) % 3, :]
        v1, v2 = p1 - p0, p2 - p0
        cosang = np.sum(v1 * v2, axis=1) / (
            np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-300
        )
        angs.append(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
    return np.array(angs).T.min(axis=1)


def _signed_area(verts, tris):
    p = verts[tris]
    return 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                  - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))


def _try_collapse(verts, tris, victim, keep, orient):
    """Merge vertex victim into keep; returns None if any triangle becomes inverted or degenerate."""
    new = tris.copy()
    new[new == victim] = keep
    degen = (new[:, 0] == new[:, 1]) | (new[:, 1] == new[:, 2]) | (new[:, 0] == new[:, 2])
    new = new[~degen]
    touched = (new == keep).any(axis=1)
    area = _signed_area(verts, new[touched])
    if np.any(np.sign(area) != orient) or np.any(np.abs(area) < 1e-16):
        return None
    return new


def _try_flip(verts, tris, k, a, b, orient):
    """Flip edge (a,b) of triangle k: together with the other triangle sharing the edge, replace them by two triangles joining the two opposite vertices.
    Returns None if the edge is on the boundary or if a triangle becomes inverted or degenerate after the flip."""
    both = np.nonzero((tris == a).any(axis=1) & (tris == b).any(axis=1))[0]
    if len(both) != 2:
        return None
    k2 = int(both[0] if both[1] == k else both[1])
    t1, t2 = tris[k], tris[k2]
    c = int([x for x in t1 if x not in (a, b)][0])
    d = int([x for x in t2 if x not in (a, b)][0])
    if c == d:
        return None
    # preserve orientation: the cyclic order of t1 decides the a->b direction
    if (list(t1).index(b) - list(t1).index(a)) % 3 == 1:
        n1, n2 = [a, d, c], [d, b, c]
    else:
        n1, n2 = [b, d, c], [d, a, c]
    cand = np.array([n1, n2], dtype=np.int64)
    area = _signed_area(verts, cand)
    if np.any(np.sign(area) != orient) or np.any(np.abs(area) < 1e-16):
        return None
    new = tris.copy()
    new[k], new[k2] = cand[0], cand[1]
    return new


def fix_slivers(verts, tris, pinned, min_angle_deg=1.0, tol=None, max_ops=200):
    """Fallback: after the two mmg passes a few elements with minimum angle < 1 degree occasionally remain; two cases:
      needle (shortest edge < tol): merge the non-pinned endpoint into the other one;
      cap (one angle close to 180 degrees, height < tol): flip the long edge if it is interior; otherwise merge the apex into its nearest neighbor, or, if the apex is pinned
          (domain boundary vertex), merge the nearest non-pinned neighbor into the apex. The three points are nearly collinear, the geometry changes only by the arc height (< tol).
    Any operation that inverts or degenerates a triangle is undone. Returns (verts, tris, n_ops)."""
    verts = np.asarray(verts, dtype=np.float64).copy()
    tris = np.asarray(tris, dtype=np.int64).copy()
    pinned = set(int(i) for i in np.asarray(pinned).ravel())
    n_ops = 0
    while n_ops < max_ops:
        tmin = _tri_min_angles(verts, tris)
        bad = np.nonzero(tmin < min_angle_deg)[0]
        if len(bad) == 0:
            break
        orient = np.sign(np.median(_signed_area(verts, tris)))
        progressed = False
        for k in bad[np.argsort(tmin[bad])]:
            t = [int(x) for x in tris[k]]
            if len(set(t)) < 3:
                continue
            e = [(t[i], t[(i + 1) % 3]) for i in range(3)]
            lens = np.array([np.linalg.norm(verts[b] - verts[a]) for a, b in e])
            j_short, j_long = int(np.argmin(lens)), int(np.argmax(lens))
            new = None
            if tol is None or lens[j_short] < tol:  # needle
                a, b = e[j_short]
                if not (a in pinned and b in pinned):
                    victim, keep = (a, b) if a not in pinned else (b, a)
                    new = _try_collapse(verts, tris, victim, keep, orient)
            if new is None:  # cap
                a, b = e[j_long]
                apex = [x for x in t if x not in (a, b)][0]
                height = 2.0 * abs(_signed_area(verts, tris[k:k + 1])[0]) / max(lens[j_long], 1e-300)
                if tol is None or height < tol:
                    new = _try_flip(verts, tris, k, a, b, orient)
                    if new is None:
                        nb = sorted((a, b), key=lambda x: np.linalg.norm(verts[x] - verts[apex]))
                        if apex not in pinned:
                            for x in nb:  # try the nearest neighbor first, the other one if rejected (inversion)
                                new = _try_collapse(verts, tris, apex, x, orient)
                                if new is not None:
                                    break
                        else:
                            for x in nb:
                                if x not in pinned:
                                    new = _try_collapse(verts, tris, x, apex, orient)
                                    if new is not None:
                                        break
            if new is not None:
                tris = new
                n_ops += 1
                progressed = True
                break  # topology changed, recompute
        if not progressed:
            break
    return verts, tris, n_ops


def raster_connected(mask, conn=None):
    """Whether the material raster is a single connected component. conn=4 (default; the environment variable RASTER_CONN=8 restores the former behavior).

    Why 4-connectivity rather than 8-connectivity: two material blocks touching only at a corner are physically a point contact with zero stiffness; moreover the triangulated
    level set bridges a "gap one node wide" with a diagonal edge of the background mesh -- both ends of that edge are material, so linear interpolation
    marks the whole edge as material and creates a bridge that does not exist in the real geometry (measured: such a design has 1 component with 8-connectivity and
    5 with 4-connectivity on the 99 grid, separates for real only on the 137 grid, and is "connected" with an E of only 0.2% of the solid). 4-connectivity blocks exactly these two cases.
    """
    from scipy import ndimage as ndi

    if conn is None:
        conn = int(os.environ.get("RASTER_CONN", 4))
    st = ndi.generate_binary_structure(2, 1) if int(conn) == 4 else np.ones((3, 3), dtype=int)
    return int(ndi.label(np.asarray(mask, dtype=bool), structure=st)[1]) == 1


def min_interior_angle_deg(verts, tris):
    tris = np.asarray(tris)
    if len(tris) == 0:
        return None
    P = np.asarray(verts, dtype=np.float64)[tris]
    angs = []
    for k in range(3):
        p0, p1, p2 = P[:, k, :], P[:, (k + 1) % 3, :], P[:, (k + 2) % 3, :]
        v1, v2 = p1 - p0, p2 - p0
        cosang = np.sum(v1 * v2, axis=1) / (
            np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-300
        )
        angs.append(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
    return float(np.min(np.concatenate(angs)))


def compact(verts, tris):
    """Keep only the vertices referenced by triangles and renumber them (isolated vertices make the FEM stiffness matrix singular)."""
    used = np.unique(tris)
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[tris]


def dolfin_mesh_from(verts, tris):
    from dolfin import Mesh, MeshEditor, Point

    mesh = Mesh()
    ed = MeshEditor()
    ed.open(mesh, "triangle", 2, 2)
    ed.init_vertices(len(verts))
    ed.init_cells(len(tris))
    for i, p in enumerate(verts):
        ed.add_vertex(i, Point(float(p[0]), float(p[1])))
    for i, c in enumerate(tris):
        ed.add_cell(i, [int(c[0]), int(c[1]), int(c[2])])
    ed.close()
    return mesh


# ---------------------------------------------------------------- main entry
def prepare_background(field_flat, simple_pcd, Tri, thresh=0.5, snap_frac=0.15, interior_snap=False):
    """Background mesh after crossing insertion: (verts, tris, phi, required_edges, required_verts, info)."""
    verts, tris = background_from_pcd(simple_pcd, Tri)
    phi = np.asarray(field_flat, dtype=np.float64).reshape(-1) - float(thresh)
    if phi.shape[0] != verts.shape[0]:
        raise MmgMeshError(f"field length {phi.shape[0]} != number of background vertices {verts.shape[0]}")
    h = grid_spacing(verts)
    tol = snap_frac * h
    Lx, Ly = domain_extent(verts)
    phi_orig = phi.copy()
    phi = phi.copy()  # edge_crossings_snap sets phi to 0 at the nodes of near-node crossings
    # node list for merge_crossings taken along the axis of the crossings (on the unit square the x/y nodes coincide, unchanged byte for byte)
    nodes_y = np.unique(np.round(verts[:, 1], 12))
    nodes_x = np.unique(np.round(verts[:, 0], 12))
    cy = merge_crossings(
        [edge_crossings_snap(verts, phi, 0, 0.0, tol), edge_crossings_snap(verts, phi, 0, Lx, tol)],
        nodes_y, tol,
    )  # union of the y crossings on the left and right edges
    cx = merge_crossings(
        [edge_crossings_snap(verts, phi, 1, 0.0, tol), edge_crossings_snap(verts, phi, 1, Ly, tol)],
        nodes_x, tol,
    )  # union of the x crossings on the bottom and top edges
    snapped = (
        snap_interior_nodes(verts, tris, phi, phi_orig, snap_frac) if interior_snap else np.zeros(0, int)
    )
    verts2, tris2, phi2, blists = insert_boundary_points(
        verts, tris, phi, [(0, 0.0, cy), (0, Lx, cy), (1, 0.0, cx), (1, Ly, cx)],
        phi_interp=phi_orig,
    )
    req_edges, req_verts = required_from_lists(blists)
    phi2, scale, zero_idx = condition_phi(tris2, phi2, nudge_idx=req_verts)
    # merge targets = boundary Required vertices + all nodes pushed to -delta (the cut points next to them are likewise tiny offsets of <=1e-3L)
    merge_idx = np.unique(np.concatenate([req_verts, zero_idx]))
    info = {"h": h, "crossings_y": cy, "crossings_x": cx, "n_inserted": len(verts2) - len(verts),
            "phi_scale": scale, "n_zero_nudged": len(zero_idx), "n_interior_snapped": len(snapped),
            "merge_idx": merge_idx}
    return verts2, tris2, phi2, req_edges, req_verts, info


def condition_phi(tris, phi, nudge_idx, target_min=0.1, rel=1e-3):
    """mmg snaps vertex values with |phi|<1e-6; at boundary vertices (open neighborhood) it often turns a zero into +-1e-4 and cuts a new point
    next to it, with unpredictable results; the isoline cut also ignores Required edges. Therefore:
      1) scale phi globally so that the smallest nonzero |phi| >= target_min (the isoline is unchanged);
      2) vertices of nudge_idx (boundary Required vertices) with phi==0 get a tiny material-side value -rel*min|phi(neighbors)|,
         so the point mmg cuts on the edge toward the void side lies within rel*edge length of the vertex and is merged back later by merge_boundary_slivers;
      3) the other vertices with phi==0 (snapped interior nodes) stay exactly 0: mmg supports zero-valued vertices natively (edges with a zero endpoint are not cut,
         the isoline passes through the vertex). Pushing adjacent interior nodes all to -delta would create a 1e-3L thick material
         strip between them, in which mmg places points and generates 0 degree triangles.
    Returns (phi, scale, indices of all vertices that had phi==0)."""
    phi = np.asarray(phi, dtype=np.float64).copy()
    nz = np.abs(phi[phi != 0.0])
    scale = 1.0
    if len(nz):
        scale = float(min(max(1.0, target_min / nz.min()), 1e12))
    phi *= scale
    zero_idx = np.nonzero(phi == 0.0)[0]
    nudge = np.intersect1d(zero_idx, np.asarray(nudge_idx, dtype=np.int64))
    if len(nudge):
        tris = np.asarray(tris)
        for i in nudge:
            rows = tris[(tris == i).any(axis=1)]
            nb = np.unique(rows)
            vals = np.abs(phi[nb])
            vals = vals[vals > 0]
            phi[i] = -rel * (vals.min() if len(vals) else target_min)
    return phi, scale, zero_idx


def merge_boundary_slivers(overts, otris, orefs, req_coords, tol):
    """Merge the points that mmg cut next to Required vertices (<= tol, isoline cut points on the boundary or inside the domain) back into those vertices,
    and delete degenerate triangles. Legitimate interior mmg points lie at least hmin (0.27h) >> tol (0.01h) from a Required vertex; when the isoline grazes the edge at a small angle, its points can also lie <0.05h from a boundary vertex, so the tolerance cannot be relaxed further.
    Returns (overts, otris, orefs, n_merged). Requires all Required vertices to still be in the output."""
    from scipy.spatial import cKDTree

    req_coords = np.asarray(req_coords, dtype=np.float64)
    tree_out = cKDTree(overts)
    dq, oq = tree_out.query(req_coords)
    # boundary Required vertices must be kept exactly; interior nodes pushed to -delta may be moved/removed by mmg (they are not Required),
    # so merge only toward those still present in the output
    keep = dq <= 1e-9
    req_coords, oq = req_coords[keep], oq[keep]
    if len(req_coords) == 0:
        return overts, otris, orefs, 0
    tree_req = cKDTree(req_coords)
    d, j = tree_req.query(overts)
    remap = np.arange(len(overts))
    sel = (d > 1e-9) & (d <= tol)
    remap[np.nonzero(sel)[0]] = oq[j[sel]]
    otris2 = remap[otris]
    degen = (otris2[:, 0] == otris2[:, 1]) | (otris2[:, 1] == otris2[:, 2]) | (otris2[:, 0] == otris2[:, 2])
    return overts, otris2[~degen], orefs[~degen], int(sel.sum())


def mmg_level_set_mesh(field_flat, simple_pcd, Tri, thresh=0.5, hausd=None, hmin=None,
                       hmax=None, snap_frac=0.15, min_angle_deg=None, mmg_bin=None,
                       timeout=None, keep_arrays=False, interior_snap=False, extra_args=None,
                       optimize_args="env", prefilter=True):
    """CPPN field -> mmg2d body-fitted material mesh. Returns (dolfin Mesh or None, info).
    None: no material triangles, or the minimum interior angle is below the quality gate (MMG_MINANG_DEG, default 1 degree).
    If not given, hausd/hmin/hmax are 0.1h / 0.27h / 1.7h of the background grid spacing h (at 35x35 these are the
    empirically tuned 0.003 / 0.008 / 0.05).
    snap_frac: a crossing on a domain edge closer than snap_frac*h to a background node is replaced by the node (error <= 0.15h, below the worst case 0.2h
    of the rho clamp [0.1,0.9] in the template path); closer crossings make background triangles too flat, and mmg cuts needle elements next to them."""
    t0 = time.time()
    if timeout is None:
        # one pathological individual must not stall a whole generation of the evolution loop: at 99x99 a normal mmg pass takes < 0.5 s, over 10 s counts as infeasible
        timeout = float(os.environ.get("MMG_TIMEOUT", 10.0))
    verts, tris, phi, req_edges, req_verts, info = prepare_background(
        field_flat, simple_pcd, Tri, thresh, snap_frac, interior_snap
    )
    h = info["h"]
    hausd = float(os.environ.get("MMG_HAUSD", 0.1 * h)) if hausd is None else hausd
    hmin = float(os.environ.get("MMG_HMIN", 0.27 * h)) if hmin is None else hmin
    hmax = float(os.environ.get("MMG_HMAX", 1.7 * h)) if hmax is None else hmax
    if min_angle_deg is None:
        min_angle_deg = float(os.environ.get("MMG_MINANG_DEG", 1.0))
    if not (phi < 0).any():
        info.update(reason="no material", t_total=time.time() - t0)
        return None, info
    # Prefilter: if the material mask on the background nodes is not a single 8-connected component, the interpolated material region is disconnected too (region components
    # correspond one to one to node components under triangulation adjacency, and triangulation adjacency ⊆ 8-connectivity), so the mmg + FEM cost can be skipped.
    # Early random CPPNs at high resolution often resolve into hundreds or thousands of small islands; mmg then runs for a long time and still ends up disconnected.
    if prefilter:
        # Raster connectivity criterion (4-connectivity, see raster_connected): both a necessary condition for mesh connectivity (saves mmg+FEM)
        # and the formal feasibility criterion -- the mesh connectivity check cannot detect the designs it rejects ("bridged by interpolation across diagonal edges").
        # uses the raw field rather than the conditioned phi, same definition as mesh_cat in run.py and the offline analysis.
        # shape taken from the original point cloud (verts already contains the inserted boundary crossings here)
        mask = np.asarray(field_flat, dtype=np.float64).reshape(grid_shape(np.asarray(simple_pcd))) < float(thresh)
        if not raster_connected(mask):
            info.update(reason="disconnected (raster, 4-connectivity)", t_total=time.time() - t0)
            return None, info
    t1 = time.time()
    overts, otris, orefs, log = run_mmg2d(
        verts, tris, phi, req_edges, req_verts, hausd, hmin, hmax, mmg_bin, timeout,
        extra_args=extra_args,
    )
    info["t_mmg"] = time.time() - t1
    overts, otris, orefs, n_merged = merge_boundary_slivers(
        overts, otris, orefs, verts[info["merge_idx"]], tol=0.01 * h
    )
    info["n_merged"] = n_merged
    mat = otris[orefs == MMG_REF_MATERIAL]
    info.update(n_verts_out=len(overts), n_tris_out=len(otris), n_tris_material=len(mat))
    if len(mat) == 0:
        info.update(reason="no material triangles", t_total=time.time() - t0)
        return None, info
    if mat.min() < 0 or mat.max() >= len(overts):
        raise MmgMeshError("mmg2d output triangle vertex index out of range")
    mverts, mtris = compact(overts, mat)
    info["min_angle_ls"] = min_interior_angle_deg(mverts, mtris)
    # second pass: pure optimization of the material submesh. optimize_args: None skips it; "env" reads MMG_OPT_ARGS (default "-nr",
    # "off" skips it); or pass an argument list directly
    if optimize_args == "env":
        opt_env = os.environ.get("MMG_OPT_ARGS", "-nr").strip()
        optimize_args = None if opt_env.lower() == "off" else opt_env.split()
    if optimize_args is not None:
        t2 = time.time()
        try:
            mverts, mtris = optimize_material_mesh(
                mverts, mtris, verts[req_verts], hausd, hmin, hmax, extra_args=optimize_args,
                mmg_bin=mmg_bin, timeout=timeout,
            )
            mverts, mtris = compact(mverts, mtris)
        except MmgMeshError as e:
            # the second pass occasionally fails (e.g. a non-manifold submesh makes mmg drop Required vertices): fall back to the first-pass mesh and let the quality gate/
            # connectivity check decide feasibility instead of rejecting the whole individual
            info["opt_error"] = str(e)[:120]
            mverts, mtris = compact(overts, mat)
        info["t_opt"] = time.time() - t2
    # fallback collapse of remaining needle elements (domain boundary vertices stay fixed)
    from scipy.spatial import cKDTree

    dpin, ipin = cKDTree(mverts).query(verts[req_verts])
    pinned = ipin[dpin <= 1e-9]
    mverts, mtris, n_col = fix_slivers(mverts, mtris, pinned, min_angle_deg=1.0, tol=0.05 * h)
    if n_col:
        mverts, mtris = compact(mverts, mtris)
    info["n_collapsed"] = n_col
    min_ang = min_interior_angle_deg(mverts, mtris)
    info["min_angle_deg"] = min_ang
    if keep_arrays:
        info["verts"], info["tris"] = mverts, mtris
        info["bg_verts"], info["bg_tris"], info["bg_phi"] = verts, tris, phi
    if min_ang is not None and min_ang < min_angle_deg:
        info.update(reason=f"min angle {min_ang:.3f} < {min_angle_deg}", t_total=time.time() - t0)
        return None, info
    mesh = dolfin_mesh_from(mverts, mtris)
    # area and boundary length computed directly from the arrays (equivalent to assemble(1*dx)/assemble(1*ds)), so getfit can skip two assemblies
    info["area"] = float(np.abs(_signed_area(mverts, mtris)).sum())
    eb = np.sort(np.concatenate([mtris[:, [0, 1]], mtris[:, [1, 2]], mtris[:, [2, 0]]]), axis=1)
    eu, cnt = np.unique(eb, axis=0, return_counts=True)
    bnd = eu[cnt == 1]
    info["boundary_length"] = float(np.linalg.norm(mverts[bnd[:, 1]] - mverts[bnd[:, 0]], axis=1).sum())
    info.update(n_verts=len(mverts), n_tris=len(mtris), t_total=time.time() - t0)
    return mesh, info

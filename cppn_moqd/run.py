"""Experiment driver: settings, point clouds, decoding, fitness evaluation and the evolution run.

Run it through the entry point:  python -m cppn_moqd sym4 | sym_rotate | thermo
  sym4, sym_rotate  metamaterial unit cell with p4mm / p4 symmetry; homogenized Young's modulus (max) and Poisson's
                    ratio (min), template or mmg2d meshes, autoencoder behavior descriptor
  thermo            thermoelastic structure on a 2 x 1 domain; structural and thermal compliance (both min) at a fixed
                    volume fraction, volume-constrained decoding, global front and local mutation (THERMO_V2=1),
                    optional online multi-fidelity surrogate and learned descriptor (SUR=1)
All settings are environment variables, read at import time (the forkserver workers import this module with the same
environment); scripts/run_metamaterial.sh, scripts/run_thermo.sh and configs/thermoelastic.env give the paper's values.
The evaluations run in worker processes (evolution/parallel.py); every generation the archive, its log and the
figures fit.png and map.png are written to the working directory.
"""
import multiprocessing
import os
import time

import copy
import gc
import pickle
import random
from itertools import count
import neat
import numpy as np
from cppn_moqd.geometry import connectivity as hc
from cppn_moqd.evolution.parallel import ParallelEvaluator
from cppn_moqd.archive.cvt_archive import Archive
from cppn_moqd.metamaterial.homogenization import getfit
from cppn_moqd.thermoelastic.fem import thermo_fit
from cppn_moqd.geometry import utils
from cppn_moqd.geometry.fenics_mesh import getmesh
from cppn_moqd.geometry.contour import find_contour, triangulation, get_outside_Tri
from cppn_moqd.evolution.moqd import NEAT, train_vae, bd
from cppn_moqd.geometry.mmg import mmg_level_set_mesh, MmgMeshError, raster_connected
from cppn_moqd.cppn.forward import fast_activate_batch
from cppn_moqd.thermoelastic.decoding import quad_features, VolumeDecoder, fix_output_activation, material_mask
from cppn_moqd.thermoelastic.variation import GlobalFront, make_reproduce_v2
from cppn_moqd.surrogate import online   # online hybrid surrogate (SUR=1): coarse solution in the worker pool + residual CNN in the main process
from cppn_moqd.cppn.genome import CustomGenome
from cppn_moqd.archive.autoencoder import Autoencoder
import torch.optim as optim
import torch
import matplotlib

matplotlib.use("Agg")  # no display on the server
import matplotlib.pyplot as plt

# data files of the package, and the NEAT settings in <repository>/configs
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(os.path.dirname(PKG_DIR), "configs")
CENTROIDS = os.path.join(PKG_DIR, "archive", "centroids_400_dim2.dat")


# pcd
def sym4_pcd(shapex, shapey):
    l = 2 * shapex + 1
    w = 2 * shapey + 1
    x = np.linspace(0, 1, l)
    y = np.linspace(0, 1, w)
    X = np.zeros((w, l))
    Y = np.zeros((w, l))
    X[:, :] = x
    Y[:, :] = y.reshape(-1, 1)
    input_xy = np.stack((X.flatten(), Y.flatten()), axis=1)
    for i in range(2):
        input_xy[:, i] = utils.normalize(input_xy[:, i], 0, 1)  # [-1,1]
    #   mirror about y=x in the first quadrant
    for i, p in enumerate(input_xy):
        if p[1] >= p[0] and all(p >= 0):
            temp = input_xy[i][0]
            input_xy[i][0] = input_xy[i][1]
            input_xy[i][1] = temp

        # rotation transforms
        mid_x = (w - 1) / 2
        mid_y = (l - 1) / 2
        last_x = w - 1
        last_y = l - 1
        # left-right mirror symmetry
        for j in range(l):
            for i in range(w):
                if i < mid_x:
                    input_xy[j * w + i] = input_xy[j * w + last_x - i]
        # top-bottom mirror symmetry
        for j in range(w):
            for i in range(l):
                if i < mid_y:
                    input_xy[j + i * w] = input_xy[j + w * (last_y - i)]
    return input_xy


def sym_rotate(shapex, shapey):
    """Representative-point folding for C4 rotational symmetry: in the first quadrant (positive half-axes included), the
    coordinates of the three 90° rotation images of every point are replaced by that point, so sampling the CPPN on the
    folded point cloud gives a rotationally symmetric field (no mirror constraint, chiral layouts allowed)."""
    R_90_clw = [[0, -1], [1, 0]]
    R_90_aclw = [[0, 1], [-1, 0]]
    R_180_aclw = [[-1, 0], [0, -1]]
    l = 2 * shapex + 1
    w = 2 * shapey + 1
    x = np.linspace(-1, 1, l)
    y = np.linspace(-1, 1, w)
    X = np.zeros((w, l))
    Y = np.zeros((w, l))
    X[:, :] = x
    Y[:, :] = y.reshape(-1, 1)
    input_xy = np.stack((X.flatten(), Y.flatten()), axis=1)
    input_xy = np.round(input_xy, decimals=4)
    old_input_xy = copy.deepcopy(input_xy)

    # # rotation: indexing through the pcd would be simpler
    for p in old_input_xy:
        if all(p >= 0):
            # 4
            p_rotate_90 = np.dot(p, R_90_clw)
            p_index = np.where(
                (old_input_xy[:, 0] == p_rotate_90[0])
                & (old_input_xy[:, 1] == p_rotate_90[1])
            )
            input_xy[p_index] = p

            # 3
            p_rotate_180 = np.dot(p, R_180_aclw)
            p_index = np.where(
                (old_input_xy[:, 0] == p_rotate_180[0])
                & (old_input_xy[:, 1] == p_rotate_180[1])
            )
            input_xy[p_index] = p

            # w
            p_rotate_neg90 = np.dot(p, R_90_aclw)
            p_index = np.where(
                (old_input_xy[:, 0] == p_rotate_neg90[0])
                & (old_input_xy[:, 1] == p_rotate_neg90[1])
            )
            input_xy[p_index] = p

    return input_xy


def generate_samples(vae, num_samples=10, device="cpu"):
    # run the model in evaluation mode
    vae.eval()

    with torch.no_grad():
        # sample the latent code z from a standard normal distribution
        z = torch.randn(num_samples, 2).to(device)

        # generate samples with the decoder
        generated = vae.decoder(z)

        # take the mean part of the decoder output (used to generate images)
        samples = (
            generated.cpu().numpy()
        )  # samples is a numpy array of shape (num_samples, input_dim)

        return samples


def point_xy(shapex, shapey):
    l = 2 * shapex + 1
    w = 2 * shapey + 1
    x = np.linspace(0, 1, l)
    y = np.linspace(0, 1, w)
    X = np.zeros((w, l))
    Y = np.zeros((w, l))

    X[:, :] = x
    Y[:, :] = y.reshape(-1, 1)
    input_xy = np.stack((X.flatten(), Y.flatten()), axis=1)
    # normalize the input_xyz
    for i in range(2):
        input_xy[:, i] = utils.normalize(input_xy[:, i], 0, 1)  # [-1,1]
    return input_xy


def point_xy_rect(shapex, shapey, Lx, Ly):
    """Point cloud of the rectangular domain [0,Lx]x[0,Ly], same convention as point_xy: (p+1)/2 is the physical coordinate (getmesh and the mmg background mesh both use this mapping)."""
    p = (point_xy(shapex, shapey) + 1.0) / 2.0
    p[:, 0] *= Lx
    p[:, 1] *= Ly
    return p * 2.0 - 1.0


def thermo_cppn_pcd(shapex, shapey, Lx, Ly, mirror=True):
    """CPPN inputs of the thermoelastic task: physical coordinates normalized to [-1,1]^2 (same scale as the homogenization task);
    with mirror=True they are mirrored left-right about x=Lx/2 (the problem itself is left-right symmetric: both walls clamped,
    load at the midpoint, uniform heat flux), so only |x| is used."""
    p = (point_xy(shapex, shapey) + 1.0) / 2.0  # [0,1]^2
    inp = np.stack([p[:, 0] * 2.0 - 1.0, p[:, 1] * 2.0 - 1.0], axis=1)
    if mirror:
        inp[:, 0] = np.abs(inp[:, 0])
    return inp


# task: homog (periodic homogenization, Max E / Min nu, default) / thermo (thermoelastically coupled beam, Min Cs / Min Ct, see thermoelastic/fem.py)
# python -m cppn_moqd thermo sets TASK=thermo (see __main__.py)
TASK = os.environ.get("TASK", "homog").strip().lower()
if TASK not in ("homog", "thermo"):
    raise ValueError(f"unknown TASK: {TASK!r} (use homog or thermo)")
# symmetry of the metamaterial examples: python -m cppn_moqd sym4 / sym_rotate sets SYM_MODE (see __main__.py);
# the forkserver workers import this module with the same environment
SYM_MODE = os.environ.get("SYM_MODE", "sym4").strip().lower()
if SYM_MODE not in ("sym4", "sym_rotate"):
    raise ValueError(f"unknown sym mode: {SYM_MODE!r} (use sym4 or sym_rotate)")
# mesher: template (structured mesh + contour snapping) / mmg2d (level-set body-fitted remeshing, see geometry/mmg.py).
# p4 (sym_rotate) uses mmg2d by default: its cell has no mirror lines, so template nodes on opposite edges do not
# coincide, dolfin leaves them unpaired (the periodicity is lost), and slits narrower than the template grid are filled.
MESHER = os.environ.get("MESHER", "mmg2d" if (TASK == "homog" and SYM_MODE == "sym_rotate") else "template").strip().lower()
if MESHER not in ("template", "mmg2d"):
    raise ValueError(f"unknown MESHER: {MESHER!r} (use template or mmg2d)")
# linear solver: template keeps the original cg; the mmg body-fitted mesh may contain flat elements with angles of a few degrees, where unpreconditioned CG does not converge, so the default is lu
FEM_SOLVER = os.environ.get("FEM_SOLVER", "cg" if MESHER == "template" else "lu").strip().lower()
# sampling resolution of mmg2d (background mesh 2*MESH_SHAPEX+1), decoupled from the 35x35 decoding used by the VAE/behavior descriptor;
# verification: on a 35 background mmg cannot resolve thin hinges, 69 is close to converged and faster than template@69
# p4 samples at 69x69 by default (MESH_SHAPEX 34, thin hinges); p4mm keeps 35x35
MESH_SHAPEX = int(os.environ.get("MESH_SHAPEX", (34 if SYM_MODE == "sym_rotate" else 17) if TASK == "homog" else 100))

# Fourier features (thermo only): a CPPN with raw (x,y) inputs can only express low frequencies, and in tests it evolved only large bowl/U shapes;
# with lifted inputs a network of the same size can express columns/trusses. Turning it off (THERMO_FOURIER=0) returns to the 2D raw coordinate inputs.
THERMO_FOURIER = os.environ.get("THERMO_FOURIER", "1").strip() == "1" and TASK == "thermo"
fourier_mapper = None
# v2 mechanisms (see thermoelastic/decoding.py, variation.py): quadratic coordinate features + volume-constrained connected-component decoding + local mutation + global front
THERMO_V2 = os.environ.get("THERMO_V2", "0").strip() == "1" and TASK == "thermo"
THERMO_ENCODING = os.environ.get("THERMO_ENCODING", "quad" if THERMO_V2 else ("fourier" if THERMO_FOURIER else "xy")).strip().lower()
if THERMO_ENCODING not in ("quad", "fourier", "xy"):
    raise ValueError(f"unknown THERMO_ENCODING: {THERMO_ENCODING!r}")
THERMO_FOURIER = THERMO_FOURIER and THERMO_ENCODING == "fourier"
THERMO_VF = float(os.environ.get("THERMO_VF", 0.3))  # v2 volume target (met exactly by the decoder)

if TASK == "thermo":
    # 2x1 design domain; decoding grid (2*shapey+1)x(2*shapex+1) = 51x101, subsampled from the 101x201 resolution (equally spaced, shapey=shapex/2),
    # the VAE input is this field; geometry/FEM use the high-resolution sampling set by MESH_SHAPEX (default 201x101, h=0.01)
    THERMO_LX, THERMO_LY = 2.0, 1.0
    THERMO_MIRROR = os.environ.get("THERMO_MIRROR", "1").strip() == "1"
    shapex = int(os.environ.get("THERMO_SHAPEX", 50))
    shapey = shapex // 2
    MESH_SHAPEY = MESH_SHAPEX // 2
    if THERMO_FOURIER:
        from cppn_moqd.cppn.forward import FourierFeatureMapping

        fourier_mapper = FourierFeatureMapping(
            input_dim=2,
            num_frequencies=int(os.environ.get("THERMO_FOURIER_FREQ", 10)),
            # scale = frequency magnitude, i.e. "how wide the Fourier features open up". 0.5 (the value of an earlier version) already fragments the initial population into ~22 pieces,
            # the mean wall thickness drops by 17% and the feasible rate falls to 21%; 0.25 loses almost no expressiveness,
            # but gives only 5 pieces, wall thickness on par with raw (x,y) inputs and a feasible rate of 30%. See the measured table of _scale_scan.
            scale=float(os.environ.get("THERMO_FOURIER_SCALE", 0.25)),
            include_input=True,
        )

    def _cppn_inputs(sx, sy):
        pts = thermo_cppn_pcd(sx, sy, THERMO_LX, THERMO_LY, THERMO_MIRROR)
        if THERMO_ENCODING == "quad":
            return quad_features(pts)
        return fourier_mapper.transform(pts) if THERMO_FOURIER else pts

    sym_pcd = _cppn_inputs(shapex, shapey)
    simple_pcd = point_xy_rect(shapex, shapey, THERMO_LX, THERMO_LY)
    Tri = triangulation(shapex, shapey)
    if MESHER == "mmg2d" and MESH_SHAPEX != shapex:
        mesh_sym_pcd = _cppn_inputs(MESH_SHAPEX, MESH_SHAPEY)
        mesh_simple_pcd = point_xy_rect(MESH_SHAPEX, MESH_SHAPEY, THERMO_LX, THERMO_LY)
        mesh_Tri = triangulation(MESH_SHAPEX, MESH_SHAPEY)
    else:
        mesh_sym_pcd = None
else:
    shapex = shapey = 17
    MESH_SHAPEY = MESH_SHAPEX
    sym_pcd = (
        sym_rotate(shapex, shapey)
        if SYM_MODE == "sym_rotate"
        else sym4_pcd(shapex, shapey)
    )
    simple_pcd = point_xy(shapex, shapey)
    Tri = triangulation(shapex, shapey)
    if MESHER == "mmg2d" and MESH_SHAPEX != shapex:
        from cppn_moqd.geometry.point_cloud import sym4_pcd_fast, sym_rotate_fast

        mesh_sym_pcd = (
            sym_rotate_fast(MESH_SHAPEX, MESH_SHAPEX)
            if SYM_MODE == "sym_rotate"
            else sym4_pcd_fast(MESH_SHAPEX, MESH_SHAPEX)
        )
        mesh_simple_pcd = point_xy(MESH_SHAPEX, MESH_SHAPEX)
        mesh_Tri = triangulation(MESH_SHAPEX, MESH_SHAPEX)
    else:
        mesh_sym_pcd = None
FIELD_SHAPE = (2 * shapey + 1, 2 * shapex + 1)
FIELD_DIM = FIELD_SHAPE[0] * FIELD_SHAPE[1]
V2_GRID = (2 * MESH_SHAPEY + 1, 2 * MESH_SHAPEX + 1) if TASK == "thermo" else None
V2_DECODER = VolumeDecoder(V2_GRID, THERMO_LX, THERMO_VF) if THERMO_V2 else None
if THERMO_V2:
    V2_ROWS = np.round(np.linspace(0, V2_GRID[0] - 1, FIELD_SHAPE[0])).astype(int)
    V2_COLS = np.round(np.linspace(0, V2_GRID[1] - 1, FIELD_SHAPE[1])).astype(int)
if THERMO_V2 and (MESHER != "mmg2d" or mesh_sym_pcd is None):
    raise ValueError("THERMO_V2 requires MESHER=mmg2d and MESH_SHAPEX != THERMO_SHAPEX")


# vectorized CPPN forward pass (numerically equivalent to net.activate, see cppn/forward.py); set to 0 to fall back to pointwise net.activate if problems arise
FAST_ACTIVATE = os.environ.get("FAST_ACTIVATE", "1").strip() == "1"

_eval_count = 0


# eval_genomes
def eval_genome_v2(genome, config):
    """v2 evaluation: CPPN field -> volume-constrained connected-component decoding (connected / exact volume / load attached) -> mmg -> thermo_fit.
    The VAE/archive field = the decoded mask (material=0) resampled to the decoding grid, so that the behavior descriptor sees the actual structure."""
    global _eval_count
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    raw = np.nan_to_num(fast_activate_batch(net, mesh_sym_pcd)).reshape(V2_GRID)
    mask, t, vf_r, ok = V2_DECODER.decode(raw)
    # VAE/archive field = signed distance field of the decoded mask (bandwidth 0.5, zero-centered, material < 0), see the measured comparison in VolumeDecoder.vae_field
    outputs_square = V2_DECODER.vae_field(mask, FIELD_SHAPE)
    _eval_count += 1
    if _eval_count % 20 == 0:
        gc.collect()
    if not ok:
        return [99999, 99999], [None, None], outputs_square
    mesh_field = V2_DECODER.levelset(raw, t, mask)
    try:
        mesh, minfo = mmg_level_set_mesh(mesh_field.reshape(-1), mesh_simple_pcd, mesh_Tri)
    except MmgMeshError as e:
        print(f"[mmg2d] {e}")
        mesh = None
    except Exception as e:
        import traceback

        where = traceback.extract_tb(e.__traceback__)[-1]
        print(f"[mmg2d] unexpected {type(e).__name__}: {e} (genome {genome.key}) at "
              f"{os.path.basename(where.filename)}:{where.lineno} {where.name}")
        mesh = None
    if mesh is None:
        return [99999, 99999], [None, None], outputs_square
    try:
        f1, f2, solved = _thermo_objectives(mesh)
    except Exception as e:
        import traceback

        where = traceback.extract_tb(e.__traceback__)[-1]
        print(f"[fem] unexpected {type(e).__name__}: {e} (genome {genome.key}) at "
              f"{os.path.basename(where.filename)}:{where.lineno} {where.name}")
        solved, f1, f2 = False, 99999, 99999
    violate_num = int(not hc.c_is_tri_connect_fast(mesh.cells()))
    del mesh
    if not solved or violate_num > 0:
        return [99999, 99999], [None, None], outputs_square
    return [f1, f2], [None, None], outputs_square


def eval_genome_cheap(genome, config, lite=False):
    """Cheap worker-pool evaluation for SUR=1 (online): CPPN → decoding → raster feasibility gate → pixel-FEM coarse solution + field channels + SDF,
    without mmg / FEniCS. Returns (outputs_square, payload); payload=None means decoding failed, payload['gate']=False means
    the raster gate found the design infeasible (same criterion as the gate of thermo_fit, 0 misses on 6866 designs offline); otherwise the surrogate model in the main process gives the values."""
    global _eval_count
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    raw = np.nan_to_num(fast_activate_batch(net, mesh_sym_pcd)).reshape(V2_GRID)
    mask, t, vf_r, ok = V2_DECODER.decode(raw)
    outputs_square = V2_DECODER.vae_field(mask, FIELD_SHAPE)
    _eval_count += 1
    if _eval_count % 20 == 0:
        gc.collect()
    field = np.clip((raw - t) * 4.0, -1.0, 1.0)                    # the implicit field itself (material < 0), 2nd channel of the residual network
    # exact level-set channels (crossing fractions + logit field, float64): on the sigmoid plateau the field varies by only 1e-6, and the mesher uses ratios (online.xs_exact)
    xs = online.xs_exact(raw, t, mask) if os.environ.get("SUR_XS", "1") == "1" else None
    if not ok:                                                     # decoding failed: no physics, but keep the SDF/field so the behavior descriptor can place it
        return outputs_square, online.cheap_payload(mask, net=None, field=field, bd_only=True, xs=xs)
    return outputs_square, online.cheap_payload(mask, net=net, field=field, lite=lite, xs=xs)


def eval_genome(genome, config):
    global _eval_count
    if THERMO_V2:
        return eval_genome_v2(genome, config)
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    if FAST_ACTIVATE:
        # vectorized forward pass: pointwise net.activate() on a 201x101 sampling (20k points) is slower than mmg+FEM; numerically equivalent (<1e-9)
        outputs = np.nan_to_num(fast_activate_batch(net, sym_pcd))
    else:
        outputs = []
        for point in sym_pcd:
            output = net.activate(point)
            outputs.append(output)
        outputs = np.nan_to_num(np.array(outputs))
    raw_min, raw_max = np.min(outputs), np.max(outputs)  # same statistics as utils.scale, reused for the high-resolution sampling
    outputs = utils.scale(outputs)
    outputs_square = outputs.reshape(2 * shapey + 1, -1)
    Index, X, Y, Cat = find_contour(
        a=outputs_square,
        thresh=0.5,
        pcd=simple_pcd,
        shapex=shapex,
        shapey=shapey,
        pcdtype="sym4",
    )
    x_values = X.flatten()
    y_values = Y.flatten()
    cat_values = Cat.flatten()
    index_values = Index.flatten()
    index_x_y_cat = np.concatenate(
        (
            index_values.reshape(-1, 1),
            x_values.reshape(-1, 1),
            y_values.reshape(-1, 1),
            cat_values.reshape(-1, 1),
        ),
        axis=1,
    )
    # 1,2  1 is outside, 2 is inside
    if MESHER == "mmg2d":
        # replaces only the FEM mesh; geometry/feasibility/FEM semantics are the same as on the template path. Failure means infeasible, no fallback
        outtri = None
        minfo = {}
        try:
            if mesh_sym_pcd is not None:
                # the high-resolution sampling is used only by mmg; the same affine normalization with the 35x35 min/max makes threshold 0.5 the same isocontour
                raw = np.nan_to_num(
                    fast_activate_batch(net, mesh_sym_pcd)
                    if FAST_ACTIVATE
                    else np.array([net.activate(p) for p in mesh_sym_pcd])
                )
                field = (raw - raw_min) / (raw_max - raw_min + 1e-10)
                mesh_field, mesh_pcd_, mesh_tri_ = field.flatten(), mesh_simple_pcd, mesh_Tri
                # the boundary-spanning constraint is also checked on the sampled field of the FEM mesh (same construction as the Cat of find_contour: material=1, void=2)
                mesh_cat = (field.reshape(2 * MESH_SHAPEY + 1, -1) > 0.5) + 1
            else:
                mesh_field, mesh_pcd_, mesh_tri_ = outputs_square.flatten(), simple_pcd, Tri
                mesh_cat = Cat
            # boundary spanning is a cheap necessary condition; individuals that fail it skip the cost of mmg + FEM (same result as checking afterwards)
            # (not used by the thermoelastic task: whether the boundary conditions are supported is checked by the contact-length gate of thermo_fit)
            if TASK == "homog" and not hc.handle_constarints().c_is_connect_all(mesh_cat):
                mesh = None
            else:
                mesh, minfo = mmg_level_set_mesh(mesh_field, mesh_pcd_, mesh_tri_)
        except MmgMeshError as e:
            print(f"[mmg2d] {e}")
            mesh = None
        except Exception as e:  # a meshing exception of a single odd individual counts as infeasible instead of crashing the whole run; print the location for debugging
            import traceback

            where = traceback.extract_tb(e.__traceback__)[-1]
            print(f"[mmg2d] unexpected {type(e).__name__}: {e} (genome {genome.key}) at "
                  f"{os.path.basename(where.filename)}:{where.lineno} {where.name}")
            mesh = None
        if mesh is None:
            _eval_count += 1
            return [99999, 99999], [None, None], outputs_square
        try:
            if TASK == "thermo":
                f1, f2, solved = _thermo_objectives(mesh)
            else:
                f1, f2, area, boundary_length, solved = getfit(
                    mesh, "sym4", "Max:E-Min:nu", solver=FEM_SOLVER,
                    area=minfo.get("area"), boundary_length=minfo.get("boundary_length"),
                )
        except Exception as e:  # an unexpected exception in the FEM stage likewise eliminates only this individual
            import traceback

            where = traceback.extract_tb(e.__traceback__)[-1]
            print(f"[fem] unexpected {type(e).__name__}: {e} (genome {genome.key}) at "
                  f"{os.path.basename(where.filename)}:{where.lineno} {where.name}")
            solved, f1, f2, area, boundary_length = False, -99999, 99999, 0.0, 0.0
    else:
        outtri = get_outside_Tri(Tri, index_x_y_cat)
        mesh = getmesh(index_x_y_cat, outtri)
        if TASK == "thermo":
            f1, f2, solved = _thermo_objectives(mesh)
        else:
            f1, f2, area, boundary_length, solved = getfit(
                mesh, "sym4", "Max:E-Min:nu", solver=FEM_SOLVER
            )
    handle_contraints = hc.handle_constarints()
    filtered_tri = mesh.cells()
    if TASK == "thermo":
        # connectivity (mesh triangles + raster 4-neighborhood); boundary support is checked by thermo_fit (solved=False if not met)
        cat_for_raster = mesh_cat if MESHER == "mmg2d" else Cat
        violate_num = int(not hc.c_is_tri_connect_fast(filtered_tri)) + int(
            not raster_connected(cat_for_raster == 1)
        )
    elif MESHER == "mmg2d":
        # same semantics as cal_violate_num, both constraints checked at the FEM mesh resolution: triangle connectivity uses the scipy version
        # (the original O(n^2) implementation takes seconds for a few thousand triangles), boundary spanning uses the Cat of the mesh sampling field
        violate_num = int(not hc.c_is_tri_connect_fast(filtered_tri)) + int(
            not handle_contraints.c_is_connect_all(mesh_cat)
        )
    else:
        handle_contraints.cal_violate_num(Cat, filtered_tri)
        violate_num = handle_contraints.violate_num
        # same criterion as the mmg path: corner contacts do not count as connected (see geometry.mmg.raster_connected)
        if violate_num == 0 and not raster_connected(Cat == 1):
            violate_num = 1
    # constraints handling

    if not solved or violate_num > 0:
        f1 = -99999
        f2 = 99999
    # dolfin objects (between pybind11 and Python subclasses) form reference cycles that reference counting cannot free, so run GC periodically
    del mesh, outtri, filtered_tri
    _eval_count += 1
    if _eval_count % 20 == 0:
        gc.collect()
    if TASK == "thermo":
        # both objectives are minimized (selection uses the same MIN semantics as [-E, nu]); infeasible = [99999, 99999]
        return ([99999, 99999] if (not solved or violate_num > 0) else [f1, f2]), [None, None], outputs_square
    # return [f1, -f2], [area,(len(genome.nodes)-1)/10]
    return [-f1, f2], [None, None], outputs_square


def _thermo_objectives(mesh):
    """thermo_fit wrapper: (Cs, Ct, solved); prints the reason for gate/solver failures (occasional per worker, does not flood the log)."""
    r = thermo_fit(mesh, solver=FEM_SOLVER)
    if not r["solved"] and os.environ.get("THERMO_VERBOSE", "0") == "1":
        print(f"[thermo] infeasible: {r['reason']}")
    return r["Cs"], r["Ct"], r["solved"]


def _resume_from_snapshot(evo, config, snapshot_path):
    """Resume from map_archive_meta.pkl: restore the archive and the indexers, retrain the VAE and reproject.
    The snapshot holds no VAE weights, so this step is equivalent to one of the algorithm's own periodic retraining events.
    Returns the next generation to run (RESUME_GEN environment variable or the .gen file next to the snapshot)."""
    gen_file = snapshot_path + ".gen"
    if os.environ.get("RESUME_GEN"):
        start_gen = int(os.environ["RESUME_GEN"])
    elif os.path.exists(gen_file):
        with open(gen_file) as f:
            start_gen = int(f.read().strip())
    else:
        raise ValueError(f"resuming requires the RESUME_GEN environment variable or {gen_file}")
    with open(snapshot_path, "rb") as f:
        archive = pickle.load(f)
    all_pops = [g for gs in archive.values() for g in gs]
    # node/genome keys continue from the maximum in the archive: crossover pairs homologous genes by key, so key collisions would mismatch them
    max_node = max(k for g in all_pops for k in g.nodes)
    config.genome_config.node_indexer = count(max_node + 1)
    evo.reproduction.genome_indexer = count(max(g.key for g in all_pops) + 1)
    evo.vae = evo.initialize_vae()
    evo.optimizer = evo.reset_optimizer(evo.vae)
    # anchor option (V2_AE_ANCHOR>0) / coverage-term option (V2_AE_SW>0): same train_vae arguments as the periodic retraining in NEAT.run, anchors = the behavior
    # the snapshot elites already carry. The snapshot has no AE weights, so training starts from a fresh initialization; without anchors every resume would redraw the whole map.
    # with both at 0 this is exactly the original behavior (cold-start training, no anchor).
    aw = float(os.environ.get("V2_AE_ANCHOR", 0.0))
    sw = float(os.environ.get("V2_AE_SW", 0.0))
    if aw > 0 or sw > 0:
        az = np.array([np.asarray(g.behavior, float).ravel()[:2] for g in all_pops], np.float32) \
            if all(getattr(g, "behavior", None) is not None and g.behavior[0] is not None
                   for g in all_pops) else None
        if aw > 0 and az is None:
            print("[resume] V2_AE_ANCHOR>0 but some elites have no pickled behaviour: training without the anchor",
                  flush=True)
        train_vae(evo.vae, evo.optimizer, all_pops, anchor_w=aw, anchor_z=az, sw_w=sw)
    else:
        train_vae(evo.vae, evo.optimizer, all_pops)
    bd(evo.vae, all_pops)
    evo.map_archive.archive = {}
    for g in all_pops:
        evo.map_archive.add_to_archive(g)
    print(
        f"[resume] {len(all_pops)} genomes from {snapshot_path}, "
        f"autoencoder anchor={aw} sw={sw}, "
        f"start_gen={start_gen}, node keys continue from {max_node + 1}"
    )
    return start_gen


# experiments
def run_experiment():
    # overridable through the NUM_WORKERS / CPPNMAP_GENERATIONS environment variables; the defaults keep the original behavior
    num_workers = int(os.environ.get("NUM_WORKERS", multiprocessing.cpu_count()))
    num_generations = int(os.environ.get("CPPNMAP_GENERATIONS", 10000))
    # each worker is recycled after max_tasks evaluations: legacy dolfin leaks about 0.1MB per evaluation, which is returned only when the process exits
    max_tasks = int(os.environ.get("MAX_TASKS_PER_CHILD", 50))
    resume_path = os.environ.get("RESUME_FROM")
    print(
        f"[run] TASK={TASK} SYM_MODE={SYM_MODE} MESHER={MESHER} MESH_SHAPEX={MESH_SHAPEX} FEM_SOLVER={FEM_SOLVER} "
        f"field={FIELD_SHAPE} encoding={THERMO_ENCODING if TASK == 'thermo' else '-'} v2={THERMO_V2} vf={THERMO_VF if THERMO_V2 else '-'} "
        f"fast_activate={FAST_ACTIVATE} workers={num_workers} "
        f"generations={num_generations} maxtasksperchild={max_tasks} resume={resume_path}"
    )
    # thermo uses its own config (num_inputs depends on the Fourier feature dimension; the homog configs/neat_metamaterial.ini is not affected)
    config_name = "neat_metamaterial.ini"
    if TASK == "thermo":
        config_name = os.environ.get(
            "THERMO_CONFIG",
            {"quad": "neat_thermoelastic.ini", "fourier": "neat_thermoelastic_fourier.ini",
             "xy": "neat_thermoelastic_xy.ini"}[THERMO_ENCODING],
        )
    config_path = os.path.join(CONFIG_DIR, config_name)
    config = neat.Config(
        CustomGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path,
    )
    if os.environ.get("V2_SEED"):     # seeding: random numbers of the initial population and of all mutation/selection, so that paired runs are matched and reproducible
        _seed = int(os.environ["V2_SEED"])
        random.seed(_seed); np.random.seed(_seed); torch.manual_seed(_seed)
        print(f"[run] seeded with V2_SEED={_seed}")
    if os.environ.get("THERMO_POP"):  # offspring per generation (overrides pop_size of the config), used only in the thermo task
        config.pop_size = int(os.environ["THERMO_POP"])
        print(f"[run] pop_size overridden to {config.pop_size}")
    map_archive = Archive(
        10, 10, is_cvt=True, cell_size=5, cvt_file=CENTROIDS
    )
    device = torch.device("cpu")
    vae = Autoencoder(FIELD_DIM, 2).to(device)
    optimizer = optim.Adam(vae.parameters(), lr=1e-3)
    evo = NEAT(config, map_archive, vae, optimizer)
    front = None
    if THERMO_V2:
        # global front + local-mutation reproduction (thermoelastic): replaces only reproduce; the archive/selection/VAE schedule of run() is unchanged
        front = GlobalFront(cap=int(os.environ.get("V2_FRONT_CAP", 100)))
        evo.reproduce = make_reproduce_v2(
            evo, front, p_front=float(os.environ.get("V2_P_FRONT", 0.5)),
            rel=float(os.environ.get("V2_MUT_REL", 0.10)), p_struct=float(os.environ.get("V2_P_STRUCT", 0.35)),
            p_neat=float(os.environ.get("V2_P_NEAT", 0.05)),
        )
    # Create the population, which is the top-level object for a NEAT run.

    pe = ParallelEvaluator(num_workers, eval_genome, maxtasksperchild=max_tasks)
    front_path = os.path.join(os.getcwd(), "global_front.pkl")
    _gen_counter = [0]
    # online hybrid surrogate (SUR=1, thermo v2 only): pixel-FEM coarse solution in the worker pool + residual CNN in the main process, see online.py
    SUR = None
    if os.environ.get("SUR", "0") == "1":
        if not THERMO_V2:
            raise ValueError("SUR=1 requires TASK=thermo and THERMO_V2=1")
        SUR = online.HybridSurrogate(os.getcwd())
        SUR_START_GEN = int(os.environ.get("SUR_START_GEN", 1))
        print(f"[sur] online hybrid surrogate on: start_gen={SUR_START_GEN} retrain={SUR.retrain_every} "
              f"window={SUR.store.cap} audit={SUR.n_audit} uncertain={SUR.n_unc} max_val={SUR.max_val}")

    def _f_fitness_sur(genomes, cfg, call):
        """One generation of evaluation with SUR=1: cheap evaluation (pool) → surrogate values (main) → true evaluation of the verification set (pool) → statistics/training set/retraining schedule."""
        t0 = time.time()
        jobs = [pe.pool.apply_async(eval_genome_cheap, (g, cfg)) for g in genomes]
        payloads = []
        for job, g in zip(jobs, genomes):
            out, p = job.get(timeout=pe.timeout)
            g.output = out
            g.behavior = [None, None]
            payloads.append(p)
        t_cheap = time.time() - t0
        idx_sur, idx_fail = [], []
        for i, (g, p) in enumerate(zip(genomes, payloads)):
            if p is None or not p["gate"]:
                g.fitness = [99999, 99999]          # decoding failed / raster gate infeasible: same criterion as the FEA
                g.fitness_src = "fea"
            elif p["coarse"] is None:
                idx_fail.append(i)                  # coarse solution failed → true FEA
            else:
                idx_sur.append(i)
        n = len(genomes)
        # memoization: offspring whose fine-grid mask is identical to an already verified design reuse its FEA values (same hash table), with no FEA and no prediction
        n_memo = 0
        keep = []
        for i in idx_sur:
            r = SUR.store.lookup(payloads[i]["packed"])
            if r is not None:
                genomes[i].fitness = [r[0], r[1]]
                genomes[i].fitness_src = "fea"
                genomes[i].fitness_memo = True
                n_memo += 1
            else:
                keep.append(i)
        idx_sur = keep
        if call < SUR_START_GEN:
            # warm-up generations: everything that passes the gate gets true FEA; the true values also feed the training set (kind=warmup)
            t2 = time.time()
            val = idx_sur + idx_fail
            if val:
                pe.evaluate([genomes[i] for i in val], cfg)
            for i in val:
                genomes[i].fitness_src = "fea"
            t_fea = time.time() - t2
            yc_map = {i: np.log10([payloads[i]["coarse"]["cs"], payloads[i]["coarse"]["ct"]]) for i in idx_sur}
            st = SUR.observe(call, genomes, payloads, {"warmup": val}, yc_map, dict(yc_map))
            counts = dict(n_off=n, n_gate=len(val) + n_memo, n_coarse_fail=len(idx_fail), n_sur=0, n_val_front=0,
                          n_val_cell=0, n_val_unc=0, n_val_audit=0, n_val_total=len(val),
                          n_nat2=sum(1 for i in idx_sur if payloads[i]["coarse"]["level"] == "nat2"),
                          n_refined=sum(1 for i in idx_sur if payloads[i]["coarse"].get("refined")), n_memo=n_memo)
            SUR.log_gen(call, counts, st, dict(cheap=t_cheap, predict=0.0, fea=t_fea, total=time.time() - t0))
            SUR.maybe_retrain(call)
            return
        t1 = time.time()
        SUR.poll_child()                            # background retraining finished → switch to the new model
        sub = [payloads[i] for i in idx_sur]
        yc, ph, resid, fine, fine_h = SUR.predict(sub)
        pred_used = SUR.blend(yc, ph, fine, fine_h) # designs lifted to L1.5 take the h=0.01 value (corrected by the fine residual model when it is enabled); the rest, per objective: residual model or plain coarse solution
        yc_map = {i: yc[j] for j, i in enumerate(idx_sur)}
        pred_map = {i: ph[j] for j, i in enumerate(idx_sur)}
        fineh_map = {i: fine_h[j] for j, i in enumerate(idx_sur)}
        for j, i in enumerate(idx_sur):
            g = genomes[i]
            g.fitness = [float(10.0 ** pred_used[j, 0]), float(10.0 ** pred_used[j, 1])]
            g.fitness_src = "sur"
            g.fitness_pred = pred_used[j].tolist()
            g.fitness_coarse = yc[j].tolist()
        t_predict = time.time() - t1
        # behavior descriptor → cell (needed for "one verification per cell"). SUR_BD=1 with a BD snapshot: BD of the joint network (all offspring are assigned here,
        # and the hook in run() no longer overrides them); otherwise the AE (NEAT.run then recomputes it for everyone, with the same result)
        if (SUR.bdc["on"] and SUR.bd_snap is None and SUR.bd_ready()
                and SUR.store.count() >= int(os.environ.get("SUR_BD_MIN_TRAIN", 2000))
                and not getattr(evo, "_bd_first_requested", False)):
            evo.force_rebin = True            # the branch has spread out: rebin once at the end of this generation (swap the snapshot + recompute the whole archive)
            evo._bd_first_requested = True    # request only once: afterwards the algorithm's own rebinning schedule takes over
        if SUR.bdc["on"] and SUR.bd_snap is not None:
            _bd_assign_payloads(genomes, payloads)
        elif idx_sur:
            bd(evo.vae, [genomes[i] for i in idx_sur])
        use_pol = _policy_cells([genomes[i] for i in idx_sur])
        if use_pol:
            cells = [genomes[i].policy_cell for i in idx_sur]
        else:
            cells = [evo.map_archive.find_position(genomes[i].behavior) for i in idx_sur]
        front_F = np.array([g.fitness for g in front.members], dtype=float) if front.members else None
        cell_members = None
        cell_masks = None
        _twin_on = float(os.environ.get("SUR_TWIN_JACCARD", "0") or 0) > 0

        def _pk(g):                                  # mask for the near-duplicate gate: right half of the material mask of genome.output (51x101 decoded field), same definition for members and candidates, computed once per genome
            pk = getattr(g, "_pk_coarse", None)
            if pk is None:
                mk = material_mask(np.asarray(g.output)).astype(bool)
                pk = np.packbits(mk[:, mk.shape[1] // 2:].ravel()); g._pk_coarse = pk
            return pk
        if os.environ.get("SUR_CELL_RULE", "entrant") == "entrant":   # log10 (Cs, Ct) of the current feasible elites of each cell
            cell_members = {}
            cell_masks = {} if _twin_on else None
            if use_pol:                       # group the members by the same frozen partition (same definition as cells)
                allg = [g for c in evo.map_archive.archive.values() for g in c
                        if g.fitness[0] < 99999 and g.fitness[0] > 0 and g.fitness[1] > 0]
                _policy_cells(allg)
                by = {}
                for g in allg:
                    by.setdefault(getattr(g, "policy_cell", -1), []).append(g)
                for pos, ok in by.items():
                    F = np.log10(np.array([g.fitness for g in ok], float)).reshape(-1, 2)
                    src = np.array([getattr(g, "fitness_src", "fea") != "fea" for g in ok], bool)
                    cell_members[pos] = (F, src)
                    if cell_masks is not None:
                        cell_masks[pos] = np.stack([_pk(g) for g in ok if getattr(g, "output", None) is not None]) if ok else None

            for pos, gs in ([] if use_pol else evo.map_archive.archive.items()):
                ok = [g for g in gs if g.fitness[0] < 99999 and g.fitness[0] > 0 and g.fitness[1] > 0]
                F = np.log10(np.array([g.fitness for g in ok], float)).reshape(-1, 2) if ok else np.zeros((0, 2))
                # flag the elites that themselves carry surrogate values: they get the same margin in the dominance test, so that one optimistic surrogate elite does not
                # permanently block verification for the whole cell (an asymmetry confirmed by an audit)
                src = np.array([getattr(g, "fitness_src", "fea") != "fea" for g in ok], bool)
                cell_members[pos] = (F, src)
                if cell_masks is not None and ok:
                    cell_masks[pos] = np.stack([_pk(g) for g in ok if getattr(g, "output", None) is not None])
        cand_masks = [_pk(genomes[i]) for i in idx_sur] if cell_masks is not None else None
        kinds = SUR.choose_validation(idx_sur, idx_fail, pred_used, resid,
                                      [payloads[i]["packed"] for i in idx_sur], cells, front_F, call, cell_members, cell_masks, cand_masks)
        val = [i for v in kinds.values() for i in v]
        if SUR.bdc["on"]:
            vs = set(val)
            SUR.bd_add_unlabelled([payloads[i] for i in idx_sur if i not in vs], call)
            SUR.bd_add_masks(payloads, call)        # uni: the mask reservoir takes every successfully decoded offspring of this generation (gate-infeasible ones included)
        t2 = time.time()
        keep_bd = {i: genomes[i].behavior for i in val}   # pe.evaluate overwrites behavior with the [None, None] returned by the worker
        if val:
            pe.evaluate([genomes[i] for i in val], cfg)   # true FEA (mmg + FEniCS) overwrites them with the true values
        for i in val:
            genomes[i].fitness_src = "fea"
            genomes[i].behavior = keep_bd[i]              # restore the descriptor computed in the surrogate stage with the same snapshot
        t_fea = time.time() - t2
        st = SUR.observe(call, genomes, payloads, kinds, yc_map, pred_map, fineh_map)
        counts = dict(n_off=n, n_gate=len(idx_sur) + len(idx_fail) + n_memo, n_coarse_fail=len(idx_fail),
                      n_sur=len(idx_sur) - sum(1 for i in val if i in set(idx_sur)),
                      n_val_front=len(kinds["front"]), n_val_cell=len(kinds["cell"]),
                      n_val_unc=len(kinds["uncertain"]) + len(kinds.get("budget", [])),
                      n_val_audit=len(kinds["audit"]), n_val_total=len(val),
                      n_nat2=sum(1 for p in sub if p["coarse"]["level"] == "nat2"),
                      n_refined=sum(1 for p in sub if p["coarse"].get("refined")), n_memo=n_memo)
        SUR.log_gen(call, counts, st, dict(cheap=t_cheap, predict=t_predict, fea=t_fea, total=time.time() - t0))
        SUR.maybe_retrain(call)

    _pspace = [None]

    def _policy_cells(genomes):
        """Descriptor-independent policy partition: 8 scale-invariant shape measures of the mask → frozen PCA (fitted on a reference run) → the same 400 centroids.
        The verification rule assigns cells with it, so the FEA budget of paired runs no longer depends on their own behavior descriptors (a key confound confirmed by an audit)."""
        path = os.environ.get("SUR_POLICY_SPACE", "")
        if not path:
            return False
        if _pspace[0] is None:
            from cppn_moqd.surrogate import shape_features as AC
            from scipy.spatial import cKDTree
            sp = np.load(path)
            _pspace[0] = (AC, sp, cKDTree(np.loadtxt(os.environ.get(
                "SUR_POLICY_CENTROIDS", CENTROIDS))))
            print(f"[policy] descriptor-independent validation partition loaded from {path}", flush=True)
        AC, sp, kdt = _pspace[0]
        todo = [g for g in genomes if getattr(g, "policy_cell", None) is None and getattr(g, "output", None) is not None]
        if todo:
            S = np.array([AC.shape_features(np.asarray(g.output) < 0) for g in todo])
            Z = (S - sp["mu"]) / sp["sd"]
            P = np.clip(((Z - sp["cen"]) @ sp["W"] - sp["lo"]) / np.maximum(sp["hi"] - sp["lo"], 1e-9), 0.0, 1.0)
            for g, c in zip(todo, kdt.query(P, k=1)[1]):
                g.policy_cell = int(c)
        return True

    def _bd_assign_payloads(genomes, payloads):
        """Assign behavior to one generation of offspring with the BD snapshot: every successfully decoded design
        (gate-infeasible ones and coarse-solution failures included, with zero coarse channels) goes through the network,
        which like the AE gives every design a position (infeasible individuals are still dominated within their cells);
        decoding failures are placed at the center."""
        ok = [i for i, p in enumerate(payloads) if p is not None and p.get("sdf") is not None]
        Z = SUR.bd_latent([payloads[i] for i in ok]) if ok else np.zeros((0, 2))
        oks = set(ok)
        for j, i in enumerate(ok):
            genomes[i].behavior = Z[j]
        for i in range(len(genomes)):
            if i not in oks:
                genomes[i].behavior = np.array([0.5, 0.5])
        return len(ok)

    def _bd_assign(genomes, cfg, chunk=1000):
        """Recompute behavior with the BD snapshot for arbitrary genomes (archive elites): the worker pool recomputes the lite payload
        (coarse solution at h=0.02 only), the main process runs the forward pass.
        Done in chunks: submitting everything at once would hold more than ten thousand payloads (about 76 kB each) and an
        (n, 5, 101, 101) float32 tensor at the same time."""
        n_ok = 0
        for b in range(0, len(genomes), chunk):
            gs = genomes[b:b + chunk]
            jobs = [pe.pool.apply_async(eval_genome_cheap, (g, cfg, True)) for g in gs]
            pls = [job.get(timeout=pe.timeout)[1] for job in jobs]
            n_ok += _bd_assign_payloads(gs, pls)
            del jobs, pls
        return n_ok

    def _bd_rebin(all_pops):
        """Hook for the periodic retraining events of evo (SUR_BD=1): switch to the latest BD snapshot and recompute behavior for all elites; run() then rebuilds the archive and adapts the reference vectors."""
        t0 = time.time()
        from cppn_moqd.evolution.moqd import bd_quality as _bd_quality
        SUR.poll_child()
        prev_snap, prev_swaps = SUR.bd_snap, SUR.bd_swaps
        _feas = lambda g: g.fitness is not None and g.fitness[0] < 99999 and g.fitness[1] < 99999   # noqa: E731
        _ncells = lambda gs: len({evo.map_archive.find_position(g.behavior) for g in gs                # noqa: E731
                                  if getattr(g, "behavior", None) is not None and g.behavior[0] is not None})
        cells_before = _ncells(all_pops)
        cells_before_f = _ncells([g for g in all_pops if _feas(g)])          # cells occupied by feasible elites: the QD resource
        frac_f = float(os.environ.get("SUR_BD_CELLS_FEAS_FRAC", 0))          # > 0: the candidate's number of feasible cells must also be at least this fraction of the incumbent's
        swapped = SUR.bd_swap()
        if swapped and int(os.environ.get("SUR_BD_POLISH", 0)) > 0 and SUR.bd_snap.get("mode") != "uni":
            # before the adoption test, fine-tune the descriptor head of the candidate on the current elites (see HybridSurrogate.bd_polish)
            t_p = time.time()
            P = min(len(all_pops), int(os.environ.get("SUR_BD_POLISH_N", 4000)))
            rs_ = np.random.RandomState(len(all_pops))
            psm = [all_pops[i] for i in rs_.choice(len(all_pops), P, replace=False)] if len(all_pops) > P else list(all_pops)
            pls = []
            for b in range(0, len(psm), 1000):
                jobs = [pe.pool.apply_async(eval_genome_cheap, (g, config, True)) for g in psm[b:b + 1000]]
                pls += [job.get(timeout=pe.timeout)[1] for job in jobs]
            okp = [i for i, q in enumerate(pls) if q is not None and q.get("sdf") is not None]
            if len(okp) >= 64:
                chp = [pls[i]["coarse"]["ch"] if pls[i].get("coarse") is not None
                       else np.zeros((3, online.CH, online.CH), np.float16) for i in okp]
                fld_on = bool(SUR.bd_snap["cfg"].get("field", False))
                Xp = online.build_X_from_sdf([pls[i]["sdf"] for i in okp], chp,
                                                    [pls[i]["field"] for i in okp] if fld_on else None)
                Rp = online.vae_field_rows(np.stack([pls[i]["packed"] for i in okp]))
                beh = [getattr(psm[i], "behavior", None) for i in okp]
                Ap = (np.array([np.asarray(b_, float).ravel()[:2] for b_ in beh])
                      if all(b_ is not None and b_[0] is not None for b_ in beh) else None)
                info = SUR.bd_polish(Xp, Rp, Ap, epochs=int(os.environ.get("SUR_BD_POLISH", 0)),
                                     anchor_w=float(os.environ.get("SUR_BD_POLISH_ANCHOR", 1.0)))
                del Xp, Rp
                print(f"[bd] polished the candidate descriptor on {len(okp)} archive elites: {info} "
                      f"in {time.time() - t_p:.0f}s", flush=True)
        if swapped and SUR.bd_snap.get("mode") == "uni" and int(os.environ.get("SUR_BD_RECAL", 1)) > 0:
            # unified network: calibrate the candidate on the elites before the adoption test (exact BatchNorm recomputation; with SUR_BD_WARP=1 also a per-axis rank transform)
            t_r = time.time()
            P = min(len(all_pops), int(os.environ.get("SUR_BD_RECAL_N", 4000)))
            pool_ = list(all_pops)
            if int(os.environ.get("SUR_BD_RECAL_FEAS", 0)) > 0:      # calibrate only on feasible elites (feasible designs occupy the cells; infeasible members are only background)
                feas_ = [g for g in all_pops if g.fitness is not None and g.fitness[0] < 99999 and g.fitness[1] < 99999]
                if len(feas_) >= 64:
                    pool_ = feas_
            rs_ = np.random.RandomState(len(all_pops))
            psm = [pool_[i] for i in rs_.choice(len(pool_), P, replace=False)] if len(pool_) > P else pool_
            pls = []
            for b in range(0, len(psm), 1000):
                jobs = [pe.pool.apply_async(eval_genome_cheap, (g, config, True)) for g in psm[b:b + 1000]]
                pls += [job.get(timeout=pe.timeout)[1] for job in jobs]
            wts = None
            fw = float(os.environ.get("SUR_BD_RECAL_FEAS_W", 0))             # (0,1): this share of the map mass goes to feasible elites (weighted quantiles)
            dr = float(os.environ.get("SUR_BD_RECAL_DENS", 0))               # > 0: mass debiased by 1/phenotype density (Jaccard radius dr), near-duplicates share cells
            fm = np.array([_feas(g) for g in psm], bool)
            dens_w = None
            if dr > 0:
                okp = [i for i, q in enumerate(pls) if q is not None and q.get("packed") is not None]
                if len(okp) >= 16:
                    from cppn_moqd.surrogate import descriptor_warp as _BW
                    mk = np.stack([np.unpackbits(pls[i]["packed"], count=online.HY * online.HXH)
                                   .reshape(online.HY, online.HXH).astype(bool) for i in okp])
                    dens_w = np.ones(len(psm)); dens_w[okp] = _BW.density_weights(mk, r=dr)
            if 0.0 < fw < 1.0:
                nf, ni = int(fm.sum()), int((~fm).sum())
                if nf >= 16 and ni >= 16:
                    wts = np.where(fm, fw / nf, (1.0 - fw) / ni)
            if dens_w is not None:                                           # density debiasing, keeping the mass share of each group (fw / 1 - fw)
                if wts is None:
                    wts = dens_w / dens_w.sum()
                else:
                    wts = wts * dens_w
                    for grp in (fm, ~fm):
                        if grp.any():
                            share = (fw if grp is fm else 1.0 - fw)
                            wts[grp] = wts[grp] / wts[grp].sum() * share
            info = SUR.bd_calibrate_uni(pls, recal=True, warp=int(os.environ.get("SUR_BD_WARP", 0)), weights=wts)
            if info is not None:
                info["feasible_only"] = pool_ is not all_pops and len(pool_) != len(all_pops)
                info["feas_w"] = fw if wts is not None else None
                info["dens_r"] = dr if dens_w is not None else None
                info["n_feasible"] = int(sum(_feas(g) for g in psm))
            del pls
            print(f"[bd] candidate calibrated on the archive elites: {info} in {time.time() - t_r:.0f}s", flush=True)
            zf = float(os.environ.get("SUR_BD_ZSTD_MIN", 0.08))
            if info is not None and min(info["z_std_after"]) < zf:      # still narrow after calibration: revert to the previous snapshot
                SUR.bd_snap, SUR.bd_swaps, swapped = prev_snap, prev_swaps, False
                print(f"[bd] snapshot rejected: calibrated latent still narrow (min z_std {min(info['z_std_after']):.3f} < {zf})", flush=True)
                SUR._save_bd_snap()
        if swapped:
            # the candidate descriptor must spread the elites over at least about as many cells as the incumbent. Early on the branch latent code has not spread out and squeezes the whole archive into a few cells,
            # and one such rebinning would make selection discard more than a thousand elites. Test directly on a sample and revert to the previous snapshot if it fails.
            smp = all_pops if len(all_pops) <= 800 else [all_pops[i] for i in
                                                         np.random.RandomState(0).choice(len(all_pops), 800, replace=False)]
            keep = [(g, getattr(g, "behavior", None)) for g in smp]
            _bd_assign(smp, config)
            cells_new = _ncells(smp)
            ref = len({evo.map_archive.find_position(b) for g, b in keep if b is not None and b[0] is not None})
            cells_new_f = _ncells([g for g in smp if _feas(g)])
            ref_f = len({evo.map_archive.find_position(b) for g, b in keep if _feas(g) and b is not None and b[0] is not None})
            frac = float(os.environ.get("SUR_BD_CELLS_FRAC", 0.9))   # swap only if not worse than the incumbent descriptor: an early branch would collapse the archive
            floor = max(int(frac * ref), int(os.environ.get("SUR_BD_CELLS_MIN", 40)))
            fail_f = frac_f > 0 and ref_f >= 10 and cells_new_f < int(frac_f * ref_f)
            if cells_new < floor or fail_f:
                for g, b in keep:
                    g.behavior = b
                SUR.bd_snap, SUR.bd_swaps, swapped = prev_snap, prev_swaps, False
                print(f"[bd] snapshot rejected: it separates the elites into {cells_new} cells against {ref} now "
                      f"(floor {floor}), feasible {cells_new_f} against {ref_f}; keeping the previous descriptor", flush=True)
                SUR._save_bd_snap()              # bd_swap no longer writes to disk; this only ensures disk = memory (previous snapshot or none)
        if SUR.bd_snap is None:                 # no usable BD snapshot yet: retrain the AE and reproject as in the original algorithm
            evo.vae = evo.initialize_vae()
            evo.optimizer = evo.reset_optimizer(evo.vae)
            train_vae(evo.vae, evo.optimizer, all_pops)
            bd(evo.vae, all_pops)
            print(f"[bd] rebin without BD snapshot yet: autoencoder retrained on {len(all_pops)} elites "
                  f"in {time.time() - t0:.0f}s", flush=True)
            return
        old_beh = [(g, getattr(g, "behavior", None)) for g in all_pops] if swapped else None
        q_old = _bd_quality(all_pops) if swapped else None      # quality of the incumbent descriptor on the same elites (paired comparison)
        n_ok = _bd_assign(all_pops, config)
        if swapped:
            # second adoption test, on all elites: on 800 samples the cell counts of both saturate and the ratio is biased toward 1 (smoke test: passed on the sample,
            # full archive 321 -> 245 cells). The full assignment is needed anyway, so it is wasted only when the candidate is rejected.
            cells_full = _ncells(all_pops)
            cells_full_f = _ncells([g for g in all_pops if _feas(g)])
            frac = float(os.environ.get("SUR_BD_CELLS_FRAC", 0.9))
            floor_full = max(int(frac * cells_before), int(os.environ.get("SUR_BD_CELLS_MIN", 40)))
            fail_full_f = frac_f > 0 and cells_before_f >= 10 and cells_full_f < int(frac_f * cells_before_f)
            q_new = _bd_quality(all_pops)
            _qs = lambda q: "n/a" if q is None else " ".join(f"{k} {q[k]:.3f}" for k in                       # noqa: E731
                                                            ("rho_struct", "knn_jaccard", "trust10", "cont10", "rho_row", "topo_lift") if k in q)
            print(f"[bd] adoption on the full archive: candidate {cells_full} cells vs incumbent {cells_before} "
                  f"(floor {floor_full}), feasible cells {cells_full_f} vs {cells_before_f}; "
                  f"quality incumbent [{_qs(q_old)}] candidate [{_qs(q_new)}]", flush=True)
            if cells_full < floor_full or fail_full_f:
                for g, b in old_beh:
                    g.behavior = b
                SUR.bd_snap, SUR.bd_swaps, swapped = prev_snap, prev_swaps, False
                SUR._save_bd_snap()
                print(f"[bd] snapshot rejected on the full archive: {cells_full} cells against {cells_before} "
                      f"(floor {floor_full}); behaviours restored, keeping the previous descriptor", flush=True)
                if SUR.bd_snap is None:         # same fallback as for a rejection on the sample: retrain the AE and reproject as in the original algorithm
                    evo.vae = evo.initialize_vae()
                    evo.optimizer = evo.reset_optimizer(evo.vae)
                    train_vae(evo.vae, evo.optimizer, all_pops)
                    bd(evo.vae, all_pops)
                    print(f"[bd] rebin without BD snapshot yet: autoencoder retrained on {len(all_pops)} elites "
                          f"in {time.time() - t0:.0f}s", flush=True)
                    return
        if swapped:                             # both tests passed: only now write to disk (the old file is kept as .prev)
            SUR._save_bd_snap(backup=True)
        print(f"[bd] rebin at snapshot v{SUR.bd_snap['version']} (swap {SUR.bd_swaps}, new={swapped}): "
              f"{n_ok}/{len(all_pops)} elites assigned in {time.time() - t0:.0f}s", flush=True)

    def _bd_fn(pops):
        """Per-generation hook: with SUR_BD=1 the offspring behavior is already assigned in _f_fitness_sur; unassigned ones (warm-up generations / no snapshot) use the AE."""
        todo = [g for g in pops if getattr(g, "behavior", None) is None or g.behavior[0] is None]
        if todo:
            bd(evo.vae, todo)

    if SUR is not None and SUR.bdc["on"]:
        evo.bd_fn = _bd_fn
        evo.bd_retrain_fn = _bd_rebin
        print(f"[bd] joint behavior descriptor on: loss={SUR.bdc['tag']} anchor={SUR.bdc['anchor']} "
              f"unlab={SUR.bdc['unlab']}/gen (cap {SUR.bdc['unlab_cap']}) pool={SUR.bdc['pool']}", flush=True)

    _sur_offset = [0]                           # = start_gen + 1 when resuming, so that generation numbers in the surrogate log follow the convention of a fresh run (init=0, generation g = g+1)

    def f_fitness(genomes, cfg):
        # after evaluation, merge the new individuals into the global front; saved to disk every 20 generations together with the archive snapshot
        if SUR is not None:
            _f_fitness_sur(genomes, cfg, _gen_counter[0] + _sur_offset[0])
        else:
            pe.evaluate(genomes, cfg)
        if front is not None:
            front.update(genomes)               # with SUR=1 the front accepts only individuals with fitness_src == "fea"
            _gen_counter[0] += 1
            if _gen_counter[0] % 20 == 0:
                front.save(front_path)
                print(f"[v2] {front.summary()}")
                if SUR is not None:
                    SUR.save()

    def _correct_archive(cfg):
        """End of run: correct with FEniCS all archive members that still carry surrogate values, rebuild the cells, then write map_archive_final.pkl
        (the uncorrected version is kept as map_archive_final_sur.pkl). Any plot drawn from the archive afterwards shows true values."""
        allg = [g for c in evo.map_archive.archive.values() for g in c]
        todo = [g for g in allg if getattr(g, "fitness_src", "fea") == "sur"]
        print(f"[sur] corrected-archive pass: {len(todo)} of {len(allg)} archive members carry surrogate values",
              flush=True)
        with open("map_archive_final_sur.pkl", "wb") as f:
            pickle.dump(evo.map_archive.archive, f)
        if todo:
            t0 = time.time()
            pe.evaluate(todo, cfg)
            for g in todo:
                g.fitness_src = "fea"
                g.fitness_corrected = True
            if SUR.bdc["on"] and SUR.bd_snap is not None:
                _bd_assign(todo, cfg)
            else:
                bd(evo.vae, todo)
            evo.map_archive.archive = {}
            for g in allg:
                evo.map_archive.add_to_archive(g)
            n_inf = sum(1 for g in todo if g.fitness[0] >= 99999)
            print(f"[sur] corrected {len(todo)} members in {time.time() - t0:.0f}s ({n_inf} turned out infeasible); "
                  f"archive now {sum(len(c) for c in evo.map_archive.archive.values())} members in "
                  f"{len(evo.map_archive.archive)} cells", flush=True)
        with open("map_archive_final.pkl", "wb") as f:
            pickle.dump(evo.map_archive.archive, f)
    # VAE training/projection in the main process is serial, so give it multiple threads (workers do not use torch and are unaffected; independent of OMP_NUM_THREADS=1)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 8)))
    try:
        if resume_path:
            start_gen = _resume_from_snapshot(evo, config, resume_path)
            if SUR is not None:
                loaded = SUR.load()             # sur_state.pkl / surrogate.pt / sur_store_* in the same directory (if present)
                if SUR.bdc["on"] and not loaded:
                    raise RuntimeError("SUR_BD=1 resume without sur_state.pkl: the behavior descriptors of the archive come from the BD snapshot, "
                                       "while new individuals would land in the autoencoder space, and the two cannot be mixed. Provide the surrogate state or start from scratch.")
                _sur_offset[0] = start_gen + 1
                if SUR.bdc["on"] and SUR.bd_snap is not None:   # the snapshot BD replaces the AE rebinning in _resume_from_snapshot
                    allg = [g for c in evo.map_archive.archive.values() for g in c]
                    n_ok = _bd_assign(allg, config)
                    evo.map_archive.archive = {}
                    for g in allg:
                        evo.map_archive.add_to_archive(g)
                    print(f"[bd] resumed with snapshot v{SUR.bd_snap['version']}: {n_ok}/{len(allg)} elites re-assigned", flush=True)
            if front is not None:
                fp = os.path.join(os.path.dirname(resume_path), "global_front.pkl")
                if os.path.exists(fp):
                    front.load(fp)
                    print(f"[v2] resumed {front.summary()}")
                else:  # no front snapshot: rebuild it from the archive
                    front.update([g for c in evo.map_archive.archive.values() for g in c])
                    print(f"[v2] rebuilt {front.summary()}")
        else:
            start_gen = 0
            init_pops = evo.populate()
            if THERMO_V2:
                for g in init_pops.values():
                    fix_output_activation(g, config.genome_config)
            f_fitness(list(init_pops.values()), config)
            train_vae(vae, optimizer, list(init_pops.values()))
            bd(vae, list(init_pops.values()))

            # test and generate samples
            num_samples = 10
            generated_samples = generate_samples(
                vae, num_samples=num_samples, device=torch.device("cpu")
            )

            # reshape the generated samples into 28x28 images and show them
            fig, axes = plt.subplots(1, num_samples, figsize=(15, 2))
            for i, ax in enumerate(axes):
                ax.imshow(generated_samples[i].reshape(FIELD_SHAPE), cmap="gray")
                ax.axis("off")
            plt.show()
            plt.savefig("./recon.png")
            plt.close()
            for id, g in init_pops.items():
                evo.map_archive.add_to_archive(g)
        map_archive = evo.run(
            f_fitness, num_generations=num_generations, start_gen=start_gen
        )
        if front is not None:
            front.save(front_path)
        if SUR is not None:
            SUR.wait_child()
            SUR.save()
            _correct_archive(config)
            if front is not None:                 # corrected individuals carry true FEA values and may enter the front
                front.update([g for c in evo.map_archive.archive.values() for g in c])
                front.save(front_path)
                print(f"[v2] after correction {front.summary()}", flush=True)
    finally:
        pe.close()


def main():
    """Run one experiment. Called by python -m cppn_moqd (see __main__.py)."""
    # forkserver: replacement workers fork from a clean server process and do not inherit the thread state of the main process (torch);
    # the server process re-imports this module without command-line arguments, so the mode is passed through environment variables
    os.environ["TASK"] = TASK
    os.environ["THERMO_FOURIER"] = "1" if THERMO_FOURIER else "0"
    os.environ["THERMO_V2"] = "1" if THERMO_V2 else "0"
    os.environ["THERMO_ENCODING"] = THERMO_ENCODING
    os.environ["THERMO_VF"] = str(THERMO_VF)
    os.environ["SYM_MODE"] = SYM_MODE
    os.environ["MESHER"] = MESHER
    os.environ["FEM_SOLVER"] = FEM_SOLVER
    os.environ["MESH_SHAPEX"] = str(MESH_SHAPEX)
    multiprocessing.set_start_method("forkserver")
    run_experiment()

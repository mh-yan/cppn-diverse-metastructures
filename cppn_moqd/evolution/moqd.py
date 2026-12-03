"""Multi-objective quality-diversity neuroevolution.

NEAT holds the CVT archive and the autoencoder descriptor. Every generation it reproduces from the elites of the
archive cells, evaluates the offspring, assigns them to cells by their behavior descriptor and keeps in every cell an
approximation of its Pareto front by reference-vector selection. The autoencoder is retrained on the elites at fixed
intervals and the archive is rebuilt with the new descriptor. The archive is saved every 20 generations
(map_archive_meta.pkl in the working directory).
"""
import os
import pickle
from itertools import count
import torch.nn as nn
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from cppn_moqd.archive.autoencoder import Autoencoder


def _sliced_wasserstein_uniform(z, n_proj=32):
    """Pull the 2D latent codes toward the uniform distribution on the unit square (sliced Wasserstein): squared difference to uniform samples after sorting along random directions.
    The autoencoder optimizes reconstruction only, so the latent codes tend to crowd into a small patch and many of the 400 CVT cells stay empty forever."""
    th = torch.randn(n_proj, 2, device=z.device)
    th = th / th.norm(dim=1, keepdim=True)
    pz = (z @ th.t()).sort(0)[0]
    pu = (torch.rand(z.shape[0], 2, device=z.device) @ th.t()).sort(0)[0]
    return ((pz - pu) ** 2).mean()


def train_vae(vae_model, vae_optimizer, new_pops, device="cpu", anchor_w=0.0, anchor_z=None, sw_w=0.0):
    """
    Train the VAE model and update its parameters.
    :param vae_model: VAE model
    :param vae_optimizer: optimizer
    :param vae_loss_fn: VAE loss function
    :param new_pops: new population data, usually genome objects with a vector attribute
    :param device: training device (default 'cpu', set to 'cuda' for GPU training)
    """
    loss_fn = nn.MSELoss()
    outputs = [torch.tensor(g.output.flatten(), dtype=torch.float32) for g in new_pops]
    data_tensor = torch.stack(outputs).to(device)  # convert to a PyTorch tensor
    # Anchor (V2_AE_ANCHOR>0): pull the latent codes of the new autoencoder toward the previous version's projection of the same elites, so each reassignment is only a local adjustment
    # instead of redrawing the whole map (offline test: retraining from scratch moves 91 % of the elites to another cell, with the anchor about 29 %).
    az = None
    if anchor_w > 0 and anchor_z is not None:
        az = torch.as_tensor(np.asarray(anchor_z, np.float32)).to(device)
    idx_t = torch.arange(len(data_tensor))
    dataset = TensorDataset(data_tensor, idx_t)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)  # create the DataLoader
    vae_model.train()
    for i in range(25):
        for batch, bidx in dataloader:
            batch = batch.to(device)
            batch = batch.view(batch.shape[0], -1)  # (B, field dimension); for 35x35 the same as the former view(-1, 35*35)

            vae_optimizer.zero_grad()
            z, rec = vae_model(batch)
            loss = loss_fn(batch, rec)
            if sw_w > 0 and batch.shape[0] >= 8:
                loss = loss + sw_w * _sliced_wasserstein_uniform(z)
            if az is not None:
                loss = loss + anchor_w * ((z - az[bidx]) ** 2).sum(1).mean()
            loss.backward()
            vae_optimizer.step()
            print(i, loss)


def bd_quality(pops, n_sample=400, k=10, seed=0):
    """Behavior descriptor quality after reassignment (independent of the descriptor's source, uses only behavior and structure): sampled elites, mask = VAE field < 0 (51×101),
    Spearman correlation of latent distance and Jaccard distance (structural fidelity), mean Jaccard distance to the k nearest neighbors in latent space (consistency within a cell)."""
    from scipy.stats import spearmanr
    from scipy.spatial import cKDTree
    rng = np.random.RandomState(seed)
    ok = [g for g in pops if getattr(g, "output", None) is not None and getattr(g, "behavior", None) is not None
          and g.behavior[0] is not None and g.fitness[0] < 99999]
    if len(ok) < 50:
        return None
    if len(ok) > n_sample:
        ok = [ok[i] for i in rng.choice(len(ok), n_sample, replace=False)]
    M = np.array([np.asarray(g.output).ravel() < 0 for g in ok])
    Z = np.array([np.asarray(g.behavior, float).ravel()[:2] for g in ok])
    n = len(ok)
    Mf = M.astype(np.float32)
    inter = Mf @ Mf.T
    area = Mf.sum(1)
    J = 1.0 - inter / np.maximum(area[:, None] + area[None, :] - inter, 1.0)
    iu = np.triu_indices(n, 1)
    dz = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
    rho = spearmanr(dz[iu], J[iu]).correlation
    nb = cKDTree(Z).query(Z, k=min(k + 1, n))[1][:, 1:]
    knn = float(np.mean([J[i, nb[i]].mean() for i in range(n)]))
    out = dict(n=n, rho_struct=float(rho), knn_jaccard=knn)
    try:
        # v2 (descriptor_metrics): at most 1000 elites, exact chamfer distance on the 51x101 masks, trustworthiness / continuity / row Spearman /
        # topology label purity. The two older measures are kept for comparison with earlier runs.
        from cppn_moqd.surrogate import descriptor_metrics as _E2
        ok_all = [g for g in pops if getattr(g, "output", None) is not None and getattr(g, "behavior", None) is not None
                  and g.behavior[0] is not None and g.fitness[0] < 99999]
        r2 = np.random.RandomState(seed + 1)
        sel = ok_all if len(ok_all) <= 1000 else [ok_all[i] for i in r2.choice(len(ok_all), 1000, replace=False)]
        M2 = np.array([np.asarray(g.output).reshape(51, 101) < 0 for g in sel])
        Z2 = np.array([np.asarray(g.behavior, float).ravel()[:2] for g in sel])
        pdz, _c, _g = _E2.Population(M2).score(Z2, cent=None, pairs=20000)
        s2 = _E2.summarize(pdz)
        out.update(n_v2=len(sel), trust10=s2["trust10"], cont10=s2["cont10"], rho_row=s2["rho_row"],
                   map10=s2["map10"], topo_lift=s2["topo_lift"])
    except Exception as e:                           # quality logging must not interrupt the evolution
        out["v2_error"] = repr(e)[:120]
    return out


def bd(vae_model, new_pops):
    with torch.no_grad():  # no gradients are needed at this stage
        vae_model.eval()  # set the model to evaluation mode
        for genome in new_pops:
            # get the genome's vector
            input_vector = (
                torch.tensor(genome.output.flatten(), dtype=torch.float32)
                .unsqueeze(0)
                .to("cpu")
            )  # convert to a tensor and add the batch dimension
            # get the reconstruction from the VAE model
            latent, recon = vae_model(input_vector)
            # print(latent)
            # convert to numpy, otherwise KDTree.query/np.asarray with recent numpy+torch raise
            # "only one element tensors can be converted to Python scalars"
            genome.behavior = latent[0].detach().cpu().numpy()


class NEAT:
    def __init__(self, config, archive, vae, optimizer):
        # count yields the current number first
        self.config = config
        self.genome_indexer = count(1)
        self.map_archive = archive
        self.reproduction = config.reproduction_type(
            config.reproduction_config, None, None
        )
        # each cell keeps at most p+1 individuals (one per reference vector); V2_REFS_P=49 → 50 per cell (as in Table 1 of the paper)
        self.vectors = self.reference_points(M=2, p=int(os.environ.get("V2_REFS_P", 30)))
        self.vae = vae
        # Behavior descriptor hooks (SUR_BD=1, set by run.py): bd_fn assigns the behavior of the offspring every generation; bd_retrain_fn replaces
        # "rebuild AE + reproject" at the scheduled retraining events; force_rebin requests one extra reassignment at the end of this generation (retraining counter unchanged). When both hooks are None, nothing changes.
        self.bd_fn, self.bd_retrain_fn, self.force_rebin = None, None, False
        self.optimizer = optimizer

    def populate(self):
        """
        :return: dict{id:genome}
        """
        p = self.reproduction.create_new(
            self.config.genome_type, self.config.genome_config, self.config.pop_size
        )
        return p

    def reference_points(self, M, p):

        def generator(r_points, M, Q, T, D):
            points = []
            if D == M - 1:
                r_points[D] = Q / (1.0 * T)
                points.append(r_points)
            elif D != M - 1:
                for i in range(Q + 1):
                    r_points[D] = i / T
                    points.extend(generator(r_points.copy(), M, Q - i, T, D + 1))
            return points

        ref_points = np.array(generator(np.zeros(M), M, p, p, 0))
        print(f"generate {len(ref_points)} refs")
        return ref_points

    @staticmethod
    def _objectives(pop):
        """Objective matrix used for selection; its logarithm with V2_LOG_SELECT=1 (both objectives are positive, and so is 99999 for infeasible individuals):
        Cs spans two orders of magnitude along the front, so on the raw scale all high-Cs individuals fall on the same reference direction and only one survives per cell."""
        f = np.array([g.fitness for g in pop], dtype=float)
        if os.environ.get("V2_LOG_SELECT", "0").strip() == "1":
            return np.log(np.maximum(f, 1e-12))
        return f

    def adaptation(self, pop, vectors, vectors_, M):
        fits_all = self._objectives(pop)
        z_min = np.min(fits_all, axis=0)
        z_max = np.max(fits_all, axis=0)
        vectors = vectors_ * (z_max - z_min)
        vectors = vectors / (np.linalg.norm(vectors, axis=1).reshape(-1, 1))
        neighbours = self.nearest_vectors(vectors)
        return vectors, neighbours

    def nearest_vectors(self, weights):
        sorted_cosine = -np.sort(-np.dot(weights, weights.T), axis=1)
        arccosine_weights = np.arccos(np.clip(sorted_cosine[:, 1], 0, 1))
        return arccosine_weights

    @staticmethod
    def _coarse_bits(g):
        """Right half of the material mask of genome.output (51x101 decoded field), packed into bits; cached on the genome (same definition as the near-duplicate gate in run.py)."""
        pk = getattr(g, "_pk_coarse", None)
        if pk is None:
            from cppn_moqd.thermoelastic.decoding import material_mask
            mk = material_mask(np.asarray(g.output)).astype(bool)
            pk = np.packbits(mk[:, mk.shape[1] // 2:].ravel()); g._pk_coarse = pk
        return pk

    def _families(self, pop, thr):
        """Greedy family grouping: in order of objective sum from best to worst, an individual joins a family if its Jaccard similarity to the family's representative is >= thr, else it starts a new family. Returns list[list[genome]]."""
        A = np.unpackbits(np.stack([self._coarse_bits(g) for g in pop]), axis=1).astype(np.float32)
        area = A.sum(1)
        order = np.argsort([float(sum(np.log10(max(v, 1e-9)) for v in g.fitness)) for g in pop])
        reps, fams = [], []
        for i in order:
            if reps:
                inter = A[reps] @ A[i]
                sim = inter / np.maximum(area[reps] + area[i] - inter, 1.0)
                j = int(np.argmax(sim))
                if sim[j] >= thr:
                    fams[j].append(pop[i]); continue
            reps.append(i); fams.append([pop[i]])
        return fams

    def _select_by_family(self, pop, vectors, neighbors, t, t_max):
        thr = float(os.environ.get("NEAT_FAMILY_JACCARD", 0.5))
        step = max(1, int(os.environ.get("NEAT_FAMILY_STEP", 5)))
        vs, ns = vectors[::step], neighbors[::step]
        max_fams = int(os.environ.get("NEAT_FAMILY_MAX", 0))   # > 0: maximum number of families kept per cell (ordered by the representative's objective sum, best first), 0 = no limit
        fams = self._families(pop, thr)
        if max_fams > 0:
            fams = fams[:max_fams]
        out = []
        for fam in fams:
            if len(fam) <= 1:
                out.extend(fam)
            else:
                out.extend(list(self.select_child(fam, 2, vs, ns, 2, t, t_max)))
        return out

    def select_child(self, pop, M, vectors, neighbors, alpha, t, t_max):
        # Step 1: Calculate fitness-related values
        all_f = self._objectives(pop)
        z_min = np.min(all_f, axis=0)
        translate_f = all_f - z_min

        # Calculate cosine similarity and angular distance
        cos = np.dot(translate_f, vectors.T) / (
            np.linalg.norm(translate_f, axis=1).reshape(-1, 1) + 1e-21
        )
        arc_c = np.arccos(np.clip(cos, 0, 1))

        # Assign each individual to the reference vector with the highest cosine similarity
        idx = np.argmax(cos, axis=1)

        # Initialize niches: a dictionary mapping each reference vector to its assigned individuals
        niche = {i: [] for i in range(vectors.shape[0])}
        idx_u = set(idx)
        for i in idx_u:
            niche[i] = list(np.where(idx == i)[0])

        # Step 2: Initial selection - choose one individual per occupied reference vector
        selected_indices = []
        all_gs = np.array(pop)  # Convert population to a NumPy array for indexing

        for i in range(vectors.shape[0]):
            if niche[i]:  # If the niche is not empty
                individuals = niche[i]
                arc_c_ind = arc_c[individuals, i]
                arc_c_ind = arc_c_ind / neighbors[i]
                # Calculate the modified distance
                d = np.linalg.norm(translate_f[individuals, :], axis=1) * (
                    1 + M * ((t / t_max) ** alpha) * arc_c_ind
                )
                # Select the individual with the minimum modified distance
                idx_adp = np.argmin(d)
                selected_indices.append(individuals[idx_adp])

        # Select the corresponding individuals
        select_gs = all_gs[selected_indices]

        # Step 3: Assign remaining individuals to unassigned reference vectors
        # Identify unassigned reference vectors
        unassigned_vectors = [i for i in range(vectors.shape[0]) if not niche[i]]

        if unassigned_vectors:
            # Identify unselected individuals
            all_indices = set(range(len(pop)))
            selected_set = set(selected_indices)
            unselected_indices = list(all_indices - selected_set)

            if unselected_indices:
                # For each unassigned vector, find the best unselected individual
                for i in unassigned_vectors:
                    # Calculate cosine similarity for unselected individuals with the current vector
                    cos_i = cos[unselected_indices, i]
                    # Select the individual with the highest cosine similarity
                    best_idx_in_unselected = np.argmax(cos_i)
                    best_individual = unselected_indices[best_idx_in_unselected]

                    # Append the selected individual to the final selection
                    select_gs = np.append(select_gs, all_gs[best_individual])

                    # Remove the selected individual from the unselected pool
                    unselected_indices.pop(best_idx_in_unselected)

                    # Optional: Break early if no more unselected individuals are left
                    if not unselected_indices:
                        break

        return select_gs

    # TODO make steady-state population and fixed offspring population switchable
    def reproduce(self):
        def select_population(archive, population_size):
            # get all cell positions
            cell_positions = list(archive.archive.keys())
            # choose population_size cells by index
            cell_indices = np.random.choice(
                len(cell_positions), population_size, replace=True
            )

            selected_population = []

            for idx in cell_indices:
                # get the individuals (genomes) of the current cell, accessing the cell by index
                cell_position = cell_positions[idx]
                cell_genomes = archive.archive[cell_position]

                # pick a random individual from the current cell
                selected_individual = np.random.choice(cell_genomes)
                # add it to the list of selected individuals
                selected_population.append(selected_individual)

            return selected_population

        new_pop = {}
        select_populations = select_population(self.map_archive, self.config.pop_size)
        # step 1
        for _ in range(self.config.pop_size):
            p1, p2 = np.random.choice(select_populations, 2, True)
            gid = next(self.reproduction.genome_indexer)
            child = self.config.genome_type(gid)
            child.configure_crossover(p1, p2, self.config.genome_config)
            child.mutate(self.config.genome_config)
            new_pop[gid] = child
        # elite reproduction
        for cell in self.map_archive.archive.values():
            for g in cell:
                if g.fitness[1] < 0:
                    gid = next(self.reproduction.genome_indexer)
                    child = self.config.genome_type(gid)
                    child.configure_crossover(g, g, self.config.genome_config)
                    child.mutate(self.config.genome_config)
                    new_pop[gid] = child
        return new_pop

    def initialize_vae(self):
        print("reset autoencoder")
        #  assuming VAE is your model class; adapt the input and latent-layer parameters as needed
        nput_dim = 784  # input size (e.g. a 28x28 image)
        atent_dim = 20  # latent-layer size
        vae_model = Autoencoder(self.vae.encoder[0].in_features, 2)  # create a new VAE instance (input dimension matches the current field)

        #  if a GPU is available, make sure the model is on the right device
        vae_model = vae_model.to("cpu")
        return vae_model

    def reset_optimizer(self, vae_model, lr=1e-3):
        # reinitialize the optimizer
        print("reset optimizer")
        optimizer = torch.optim.Adam(vae_model.parameters(), lr=1e-3)
        return optimizer

    def find_nega_possion(self, pops):
        for g in pops:
            if g.fitness[1] < 0:
                print(f"loss solution {g.niche} {g.fitness} !")

    def run(self, f_fitness, num_generations=5000, report_every=20, start_gen=0):
        print("begin")
        # initialize
        vectors_ = np.copy(self.vectors)
        neighbours = self.nearest_vectors(vectors_)
        # based on the centroids
        centroid = self.map_archive.centroid
        cell_vectors = {tuple(b): vectors_ for b in centroid}
        cell_neighbours = {tuple(b): neighbours for b in centroid}
        # initialize the training interval and the decay factor
        initial_training_interval = 20
        decay_factor = 1.1  # increase the training interval every so many iterations
        min_training_interval = 5  # minimum training interval
        training_interval = initial_training_interval
        acc_iter = 0
        if start_gen > 0:
            # Resume: replay the decay of the training interval; the VAE was retrained just before resuming, so reset acc_iter to the post-retraining state
            # and adapt the reference vectors of every cell once (as at the end of the retraining block in run)
            for g in range(start_gen):
                acc_iter += 1
                if acc_iter >= int(training_interval) and g != 0:
                    acc_iter = 0
                    training_interval = max(
                        training_interval * decay_factor, min_training_interval
                    )
            acc_iter = 0
            for b, gs in self.map_archive.archive.items():
                cell_vectors[b], cell_neighbours[b] = self.adaptation(
                    list(gs), cell_vectors[b], vectors_, 2
                )
        for _ in range(start_gen, num_generations):
            acc_iter += 1
            # record only the individuals not selected in this generation (accumulated across generations, main-process memory and logs grew without bound)
            unselected_pops = []
            print(f"==============gen {_}==============")
            # reproduction
            new_pops = self.reproduce()
            f_fitness(list(new_pops.values()), self.config)
            if self.bd_fn is not None:
                self.bd_fn(list(new_pops.values()))
            else:
                bd(self.vae, list(new_pops.values()))
            eval_log = os.environ.get("V2_EVAL_LOG", "").strip()
            if eval_log:  # one line per feasible individual: gen key f1 f2 bd1 bd2 (for plotting "all evaluated designs")
                with open(eval_log, "a") as fh:
                    for genome in new_pops.values():
                        if genome.fitness[0] < 99999:
                            b = np.asarray(genome.behavior, dtype=float).reshape(-1)
                            fh.write(f"{_} {genome.key} {genome.fitness[0]:.6g} {genome.fitness[1]:.6g} {b[0]:.5f} {b[1]:.5f}\n")
            for genome in new_pops.values():
                self.map_archive.add_to_archive(genome)
            # selection
            fam_on = os.environ.get("NEAT_FAMILY_NICHES", "0") == "1"
            for b, gs in self.map_archive.archive.items():
                all_pops = gs
                if len(all_pops) <= 1:
                    continue
                if fam_on:
                    # Design-family niches: within a cell, designs are first grouped into "families" by mask Jaccard >= NEAT_FAMILY_JACCARD, and each family runs
                    # RVEA selection on thinned reference vectors (every NEAT_FAMILY_STEP-th one) -- designs of different topology no longer eliminate each other
                    # on the same reference vectors, near-duplicates compete only within their own family. The front, parent sampling and verification policy are unchanged.
                    selected_pop = self._select_by_family(all_pops, cell_vectors[b], cell_neighbours[b], _, num_generations)
                else:
                    # the cell's own vectors
                    selected_pop = self.select_child(
                        all_pops,
                        2,
                        cell_vectors[b],
                        cell_neighbours[b],
                        2,
                        _,
                        num_generations,
                    )
                un_pop = [g for g in gs if g not in selected_pop]
                unselected_pops.extend(un_pop)
                self.map_archive.archive[b] = list(selected_pop)

            # find the unselected individuals with negative Poisson's ratio!
            self.find_nega_possion(unselected_pops)
            # adaptation (train only on individuals that survived selection, to keep redundant data out!)
            scheduled = acc_iter >= int(training_interval)
            if (scheduled or self.force_rebin) and _ != 0:
                all_pops = []
                for b, gs in self.map_archive.archive.items():
                    all_pops.extend(gs)
                old_pos = {id(g): b for b, gs in self.map_archive.archive.items() for g in gs}   # cell before reassignment (to count the fraction of elites that move)
                if self.bd_retrain_fn is not None:
                    self.bd_retrain_fn(all_pops)      # new behavior descriptor snapshot of the joint network + recompute the behavior of all elites
                else:
                    aw = float(os.environ.get("V2_AE_ANCHOR", 0.0))
                    sw = float(os.environ.get("V2_AE_SW", 0.0))     # reconstruction + coverage term (fill the CVT)
                    if aw > 0 or sw > 0:            # warm start + anchor to the previous projection (no reinitialization)
                        az = np.array([np.asarray(g.behavior, float).ravel()[:2] for g in all_pops], np.float32) \
                            if all(getattr(g, "behavior", None) is not None and g.behavior[0] is not None
                                   for g in all_pops) else None
                        train_vae(self.vae, self.optimizer, all_pops, anchor_w=aw, anchor_z=az, sw_w=sw)
                    else:
                        self.vae = self.initialize_vae()  # recreate the VAE model
                        self.optimizer = self.reset_optimizer(self.vae)  # reinitialize the optimizer
                        train_vae(self.vae, self.optimizer, all_pops)
                    # reassign the cells!
                    bd(self.vae, all_pops)
                self.map_archive.archive = {}
                for genome in all_pops:
                    self.map_archive.add_to_archive(genome)
                for b, gs in self.map_archive.archive.items():
                    new_vectors, new_neighbours = self.adaptation(
                        list(gs), cell_vectors[b], vectors_, 2
                    )
                    cell_vectors[b] = new_vectors
                    cell_neighbours[b] = new_neighbours
                moved = sum(1 for b, gs in self.map_archive.archive.items() for g in gs if old_pos.get(id(g)) != b)
                cap = int(os.environ.get("V2_REFS_P", 30)) + 1
                over = [(b, len(gs)) for b, gs in self.map_archive.archive.items() if len(gs) > cap]
                feas_at_risk = 0
                for b, gs in self.map_archive.archive.items():
                    if len(gs) > cap:
                        nf = sum(1 for g in gs if g.fitness[0] < 99999)
                        feas_at_risk += max(0, nf - cap)      # feasible elites that capacity could push out in the worst case
                print(f"[rebin] damage gen {_}: {len(over)} cells over capacity {cap} "
                      f"(largest {max([o[1] for o in over], default=0)}), up to {feas_at_risk} feasible elites at risk",
                      flush=True)
                q = bd_quality(all_pops)
                qmsg = "" if q is None else (f", quality(n={q['n']}) rho_struct {q['rho_struct']:.3f} knn_jaccard {q['knn_jaccard']:.3f}"
                                             + ("" if "trust10" not in q else
                                                f", v2(n={q['n_v2']}) trust10 {q['trust10']:.3f} cont10 {q['cont10']:.3f} "
                                                f"rho_row {q['rho_row']:.3f} topo_lift {q['topo_lift']:.3f}"))
                print(f"[rebin] gen {_} {'scheduled' if scheduled else 'forced'}: {len(all_pops)} elites, moved {moved} "
                      f"({moved / max(len(all_pops), 1):.2f}), cells {len(set(old_pos.values()))} -> {len(self.map_archive.archive)}{qmsg}", flush=True)
                print("training complete!")
                self.force_rebin = False
                if scheduled:
                    acc_iter = 0
                    training_interval = max(
                        training_interval * decay_factor, min_training_interval
                    )

            # one archive summary line per generation: feasible elites, cells with a feasible elite, extremes of each objective (for anytime curves, negligible cost)
            try:
                _fe = [g for gs in self.map_archive.archive.values() for g in gs if g.fitness[0] < 99999]
                _cf = sum(1 for gs in self.map_archive.archive.values()
                          if any(g.fitness[0] < 99999 for g in gs))
                _F = np.array([g.fitness for g in _fe], float) if _fe else np.zeros((1, 2))
                with open("archive_log.txt", "a") as _fh:
                    if _fh.tell() == 0:
                        _fh.write("# gen n_members n_feasible n_cells n_cells_feasible f1_min f1_max f2_min f2_max\n")
                    _fh.write(f"{_} {sum(len(v) for v in self.map_archive.archive.values())} {len(_fe)} "
                              f"{len(self.map_archive.archive)} {_cf} {_F[:, 0].min():.6g} {_F[:, 0].max():.6g} "
                              f"{_F[:, 1].min():.6g} {_F[:, 1].max():.6g}\n")
            except Exception as _e:
                print(f"[archive_log] skipped at gen {_}: {_e}", flush=True)
            _dump = int(os.environ.get("V2_DUMP_EVERY", 0))
            if _dump and _ % _dump == 0 and _ > 0:      # archive copies that are never overwritten: without them no curve over the generations can be plotted
                with open(f"archive_gen{_}.pkl.tmp", "wb") as file:
                    pickle.dump(self.map_archive.archive, file)
                os.replace(f"archive_gen{_}.pkl.tmp", f"archive_gen{_}.pkl")
                print(f"[archive] dumped archive_gen{_}.pkl", flush=True)
            if _ % report_every == 0:
                self.map_archive.display_moqd()
                # write a temporary file first and replace it atomically, so a crash mid-write cannot destroy the only snapshot
                with open("map_archive_meta.pkl.tmp", "wb") as file:
                    pickle.dump(self.map_archive.archive, file)
                os.replace("map_archive_meta.pkl.tmp", "map_archive_meta.pkl")
                # sidecar file holding "the next generation to run", for resuming with RESUME_FROM
                with open("map_archive_meta.pkl.gen", "w") as file:
                    file.write(str(_ + 1))

        # save the archive directly
        with open("map_archive_final.pkl", "wb") as file:
            pickle.dump(self.map_archive.archive, file)
        return self.map_archive

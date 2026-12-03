"""Reproduction of the thermoelastic example (THERMO_V2=1).

mutate_local       local mutation: perturbs one or two hidden nodes (input weights, bias, output weight; 10 % relative),
                   plus a few structural mutations (add a bar = a new Gaussian node, delete a node, add or delete a
                   connection, change an activation) and, with a small probability, the standard NEAT mutation
GlobalFront        global non-dominated set, kept independently of the archive and truncated by crowding distance in
                   the log objective space; half of the parents of a generation come from it
make_reproduce_v2  the reproduction that combines both, installed in place of NEAT.reproduce
"""
import copy
import os
import pickle

import numpy as np
from cppn_moqd.thermoelastic.decoding import fix_output_activation


# ------------------------------------------------------------------ 3. local mutation
def _clip(v, lo, hi):
    return float(min(max(v, lo), hi))


def add_bar(genome, gc, rng):
    """Add a random "curved bar": a new gauss hidden node connected to all inputs (random quadratic form), with a small output weight."""
    key = gc.get_new_node_key(genome.nodes)
    node = genome.create_node(gc, key)
    node.activation = "gauss"
    node.response = 1.0
    node.bias = _clip(rng.normal() * 0.5, gc.bias_min_value, gc.bias_max_value)
    genome.nodes[key] = node
    for ik in gc.input_keys:
        cg = genome.create_connection(gc, ik, key)
        cg.weight = _clip(rng.normal() * 1.0, gc.weight_min_value, gc.weight_max_value)
        cg.enabled = True
        genome.connections[(ik, key)] = cg
    for ok in gc.output_keys:
        cg = genome.create_connection(gc, key, ok)
        cg.weight = _clip(rng.normal() * 0.3, gc.weight_min_value, gc.weight_max_value)
        cg.enabled = True
        genome.connections[(key, ok)] = cg


def perturb_node(genome, gc, key, rng, rel=0.10, floor=0.3):
    node = genome.nodes[key]
    node.bias = _clip(node.bias + rng.normal() * rel * max(abs(node.bias), floor),
                      gc.bias_min_value, gc.bias_max_value)
    for (i, o), cg in genome.connections.items():
        if o == key or i == key:
            cg.weight = _clip(cg.weight + rng.normal() * rel * max(abs(cg.weight), floor),
                              gc.weight_min_value, gc.weight_max_value)


def mutate_local(genome, gc, rng=None, rel=0.10, p_struct=0.35, p_neat=0.05):
    rng = rng or np.random
    if rng.random() < p_neat:  # occasionally the standard NEAT mutation (exploration)
        genome.mutate(gc)
        fix_output_activation(genome, gc)
        return "neat"
    hidden = [k for k in genome.nodes if k not in gc.output_keys]
    what = []
    n = 1 if rng.random() < 0.7 else 2
    if hidden:
        for k in rng.choice(hidden, size=min(n, len(hidden)), replace=False):
            perturb_node(genome, gc, int(k), rng, rel)
        what.append("perturb")
    else:  # no hidden nodes: perturb the output node (direct connection weights)
        perturb_node(genome, gc, gc.output_keys[0], rng, rel)
        what.append("perturb_out")
    if rng.random() < p_struct:
        r = rng.random()
        if r < 0.45:
            add_bar(genome, gc, rng); what.append("add_bar")
        elif r < 0.65 and hidden:
            genome.mutate_delete_node(gc); what.append("del_node")
        elif r < 0.80:
            genome.mutate_add_connection(gc); what.append("add_conn")
        elif r < 0.90:
            genome.mutate_delete_connection(); what.append("del_conn")
        elif hidden:
            k = int(rng.choice(hidden))
            genome.nodes[k].activation = rng.choice(list(gc.activation_options)); what.append("act")
    return "+".join(what)


# ------------------------------------------------------------------ 4. global front
def nondominated(F):
    F = np.asarray(F, dtype=float)
    n = len(F)
    keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = (F <= F[i]).all(1) & (F < F[i]).any(1)
        if dom.any():
            keep[i] = False
    return keep


def crowding_truncate(F, cap):
    """Remove points one at a time by crowding distance in the log objective space down to cap; returns the kept indices (end points are always kept)."""
    idx = list(range(len(F)))
    L = np.log(np.maximum(np.asarray(F, float), 1e-12))
    while len(idx) > cap:
        sub = L[idx]
        d = np.zeros(len(idx))
        for j in range(2):
            order = np.argsort(sub[:, j])
            rng_ = sub[order[-1], j] - sub[order[0], j] + 1e-12
            d[order[0]] = d[order[-1]] = np.inf
            for a in range(1, len(order) - 1):
                d[order[a]] += (sub[order[a + 1], j] - sub[order[a - 1], j]) / rng_
        idx.pop(int(np.argmin(d)))
    return idx


class GlobalFront:
    def __init__(self, cap=100):
        self.cap = cap
        self.members = []  # list of genome deep-copies (with .fitness, .output)

    def update(self, genomes):
        pool = list(self.members)
        seen = {tuple(np.round(g.fitness, 9)) for g in pool}
        for g in genomes:
            f = getattr(g, "fitness", None)
            if f is None or f[0] >= 99999 or f[1] >= 99999:
                continue
            if getattr(g, "fitness_src", "fea") != "fea":  # surrogate values never enter the front (SUR=1, see online.py)
                continue
            key = tuple(np.round(f, 9))
            if key in seen:
                continue
            seen.add(key)
            pool.append(copy.deepcopy(g))
        if not pool:
            return
        F = np.array([g.fitness for g in pool], dtype=float)
        keep = nondominated(F)
        pool = [g for g, k in zip(pool, keep) if k]
        if len(pool) > self.cap:
            F = np.array([g.fitness for g in pool], dtype=float)
            pool = [pool[i] for i in crowding_truncate(F, self.cap)]
        self.members = sorted(pool, key=lambda g: g.fitness[0])

    def sample(self, n, rng=None):
        """Sample parents from the front. By default weighted by the "share of arc length along the front curve" (V2_FRONT_SAMPLING=crowding):
        the weight of each point = the half arc lengths on its two sides (both axes log-scaled and normalized), so points at both ends of a
        long gap are chosen as parents more often and offspring are more likely to land in the gap. With uniform sampling 61 of 100 slots
        crowd into the steepest segment, and the flat tail is filled only by chance."""
        rng = rng or np.random
        m = len(self.members)
        if m < 3 or os.environ.get("V2_FRONT_SAMPLING", "crowding").strip() != "crowding":
            return [self.members[i] for i in rng.randint(0, m, size=n)]
        F = np.array([g.fitness for g in self.members], dtype=float)
        L = np.log(np.maximum(F, 1e-12))
        L = (L - L.min(0)) / (L.max(0) - L.min(0) + 1e-12)   # normalize both axes to [0,1]
        order = np.argsort(L[:, 0])
        P = L[order]
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)        # arc-length segments along the front curve
        w_sorted = np.zeros(m)
        w_sorted[:-1] += 0.5 * seg
        w_sorted[1:] += 0.5 * seg                               # each point = half arc lengths on its two sides → points at both ends of long gaps get large weights
        w = np.zeros(m); w[order] = w_sorted
        w = w + 1e-3 * w.sum() / m
        w = w / w.sum()
        return [self.members[i] for i in rng.choice(m, size=n, p=w)]

    def save(self, path):
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(self.members, f)
        os.replace(tmp, path)

    def load(self, path):
        with open(path, "rb") as f:
            self.members = pickle.load(f)
        return self

    def summary(self):
        if not self.members:
            return "front empty"
        F = np.array([g.fitness for g in self.members])
        return (f"front {len(F)}: Cs {F[:, 0].min():.3f}..{F[:, 0].max():.3f}  "
                f"Ct {F[:, 1].min():.4f}..{F[:, 1].max():.4f}")


# ------------------------------------------------------------------ 5. reproduction (replaces NEAT.reproduce)
def make_reproduce_v2(neat_obj, front, p_front=0.5, rel=0.10, p_struct=0.35, p_neat=0.05):
    """Returns a reproduce() bound to the NEAT instance: half of the parents come from the global front, half from archive cells (original logic),
    crossover unchanged, mutation replaced by mutate_local. No elitism (the fitness[1]<0 rule never triggers for this task)."""
    cfg = neat_obj.config

    parent_feas = os.environ.get("V2_PARENT_FEAS", "0") == "1"   # archive parents: only feasible members of their cell (if there are any, otherwise any member)

    def _feasible(g):
        f = getattr(g, "fitness", None)
        return f is not None and f[0] is not None and 0 < f[0] < 99999 and 0 < f[1] < 99999

    def select_population(archive, population_size):
        cell_positions = list(archive.archive.keys())
        cell_indices = np.random.choice(len(cell_positions), population_size, replace=True)
        out = []
        for idx in cell_indices:
            cell_genomes = archive.archive[cell_positions[idx]]
            if parent_feas:
                ok = [g for g in cell_genomes if _feasible(g)]
                if ok:
                    cell_genomes = ok
            out.append(np.random.choice(cell_genomes))
        return out

    def reproduce():
        new_pop = {}
        arch_parents = select_population(neat_obj.map_archive, cfg.pop_size)
        use_front = len(front.members) >= 2
        for _ in range(cfg.pop_size):
            if use_front and np.random.random() < p_front:
                p1, p2 = front.sample(2)
            else:
                p1, p2 = np.random.choice(arch_parents, 2, True)
            gid = next(neat_obj.reproduction.genome_indexer)
            child = cfg.genome_type(gid)
            child.configure_crossover(p1, p2, cfg.genome_config)
            mutate_local(child, cfg.genome_config, np.random, rel=rel, p_struct=p_struct, p_neat=p_neat)
            fix_output_activation(child, cfg.genome_config)
            new_pop[gid] = child
        return new_pop

    return reproduce

"""Batched forward pass of a CPPN, and random Fourier input features.

fast_activate_batch(net, X) evaluates a neat-python FeedForwardNetwork on all points at once with NumPy, node by node.
The activation functions copy neat/activations.py, including its gains and clamps, so the result equals calling
net.activate() point by point (to 1e-9) at a fraction of the cost.
FourierFeatureMapping maps (x, y) to [x, y, sin(2 pi B x), cos(2 pi B x)] with a fixed random B (an optional input
encoding of the thermoelastic example, THERMO_ENCODING=fourier).
"""
import numpy as np


class FourierFeatureMapping:
    """Random Fourier features of Tancik et al. 2020. output_dim = input_dim + 2*num_frequencies."""

    def __init__(self, input_dim=2, num_frequencies=10, scale=0.5, include_input=True, seed=42):
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.scale = scale
        self.include_input = include_input
        rng = np.random.RandomState(seed)  # fixed seed: the main process, the workers and resumed runs must use the same B
        self.B = rng.randn(num_frequencies, input_dim) * scale
        self.output_dim = 2 * num_frequencies + (input_dim if include_input else 0)

    def transform(self, coords):
        coords = np.asarray(coords, dtype=np.float64)
        single = coords.ndim == 1
        if single:
            coords = coords.reshape(1, -1)
        proj = 2.0 * np.pi * coords @ self.B.T
        parts = ([coords] if self.include_input else []) + [np.sin(proj), np.cos(proj)]
        out = np.concatenate(parts, axis=1)
        return out[0] if single else out


# ---------------------------------------------------------------- NumPy replicas of the neat activation functions
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(5.0 * z, -60.0, 60.0)))


def _tanh(z):
    return np.tanh(np.clip(2.5 * z, -60.0, 60.0))


def _sin(z):
    return np.sin(np.clip(5.0 * z, -60.0, 60.0))


def _gauss(z):
    return np.exp(-5.0 * np.clip(z, -3.4, 3.4) ** 2)


def _softplus(z):
    return 0.2 * np.log1p(np.exp(np.clip(5.0 * z, -60.0, 60.0)))


NP_ACTS = {
    "sigmoid": _sigmoid,
    "tanh": _tanh,
    "sin": _sin,
    "gauss": _gauss,
    "relu": lambda z: np.maximum(z, 0.0),
    "elu": lambda z: np.where(z > 0.0, z, np.exp(np.clip(z, -60.0, 60.0)) - 1.0),
    "lelu": lambda z: np.where(z > 0.0, z, 0.005 * z),
    "selu": lambda z: np.where(z > 0.0, 1.0507009873554804934193349852946 * z,
                               1.0507009873554804934193349852946 * 1.6732632423543772848170429916717
                               * (np.exp(np.clip(z, -60.0, 60.0)) - 1.0)),
    "softplus": _softplus,
    "identity": lambda z: z,
    "clamped": lambda z: np.clip(z, -1.0, 1.0),
    "inv": lambda z: np.where(np.abs(z) < 1e-300, z, 1.0 / np.where(np.abs(z) < 1e-300, 1.0, z)),
    "log": lambda z: np.log(np.maximum(z, 1e-7)),
    "exp": lambda z: np.exp(np.clip(z, -60.0, 60.0)),
    "abs": np.abs,
    "hat": lambda z: np.maximum(0.0, 1.0 - np.abs(z)),
    "square": lambda z: z ** 2,
    "cube": lambda z: z ** 3,
}

NP_AGGS = {
    "sum": lambda vals: np.sum(vals, axis=0),
    "product": lambda vals: np.prod(vals, axis=0),
    "max": lambda vals: np.max(vals, axis=0),
    "min": lambda vals: np.min(vals, axis=0),
    "maxabs": lambda vals: vals[np.argmax(np.abs(vals), axis=0), np.arange(vals.shape[1])],
    "mean": lambda vals: np.mean(vals, axis=0),
    "median": lambda vals: np.median(vals, axis=0),
}


def fast_activate_batch(net, X):
    """net: neat.nn.FeedForwardNetwork; X: (P, n_inputs) -> (P, n_outputs).
    Numerically equivalent to pointwise net.activate(x) (same topological order of node_evals, same activation/aggregation formulas)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.shape[1] != len(net.input_nodes):
        raise ValueError(f"input dimension {X.shape[1]} != number of network input nodes {len(net.input_nodes)}")
    values = {k: X[:, i] for i, k in enumerate(net.input_nodes)}
    for k in net.output_nodes:
        values.setdefault(k, np.zeros(len(X)))
    for node, act_func, agg_func, bias, response, links in net.node_evals:
        name_a = getattr(act_func, "__name__", "").replace("_activation", "")
        name_g = getattr(agg_func, "__name__", "").replace("_aggregation", "")
        if name_a not in NP_ACTS or name_g not in NP_AGGS:
            raise KeyError(f"activation/aggregation not replicated: {name_a}/{name_g}")
        if links:
            stacked = np.stack([values[i] * w for i, w in links])
            s = NP_AGGS[name_g](stacked)
        else:
            s = np.zeros(len(X))
        values[node] = NP_ACTS[name_a](bias + response * s)
    return np.stack([values[k] for k in net.output_nodes], axis=1)

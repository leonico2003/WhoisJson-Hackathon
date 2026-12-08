"""Regresores multisalida sobre modos atmosféricos y del residuo WRF."""

import numpy as np
import torch
from torch import nn


def solve_ridge(features, target, penalty):
    gram = features.T @ features
    gram.diagonal().add_(len(features) * penalty)
    return torch.linalg.solve(gram, features.T @ target)


def spline_features(x):
    knots = x.new_tensor([-1., 0., 1.])
    hinges = (x.unsqueeze(-1) - knots).relu().flatten(1)
    return torch.cat((torch.ones_like(x[:, :1]), x, hinges), dim=1)


class TreeBank(nn.Module):
    """Árboles binarios multisalida, empaquetados para inferencia por lote."""

    def __init__(self, features, cuts, leaves, weights):
        super().__init__()
        for name, tensor in dict(features=features, cuts=cuts, leaves=leaves, weights=weights).items():
            self.register_buffer(name, tensor)

    def forward(self, x):
        tree = torch.arange(len(self.weights), device=x.device)
        node = torch.zeros((len(x), len(tree)), dtype=torch.long, device=x.device)
        for _ in range(self.leaves.shape[1].bit_length() - 1):
            column = self.features[tree, node]
            value = x.gather(1, column)
            node = 2 * node + 1 + (value > self.cuts[tree, node]).long()
        outputs = self.leaves[tree, node - self.features.shape[1]]
        return (outputs * self.weights[None, :, None]).sum(1)

    @classmethod
    def fit(cls, x, y, boosting, depth=4, count=40):
        rng = np.random.default_rng(0)
        nleaves = 2 ** depth
        columns = np.zeros((count, nleaves - 1), dtype=np.int64)
        cuts = np.zeros_like(columns, dtype=np.float32)
        leaves = np.zeros((count, nleaves, y.shape[1]), dtype=np.float32)
        weights = np.full(count, 0.15 if boosting else 1 / count, np.float32)
        residual = y.copy()
        for tree in range(count):
            nodes = [rng.integers(len(x), size=len(x)) if not boosting else np.arange(len(x))]
            for node in range(nleaves - 1):
                rows = nodes[node]
                best_gain = -1.
                left = np.ones(len(rows), dtype=bool)
                if len(rows) >= 8:
                    for feature in rng.choice(x.shape[1], size=8, replace=False):
                        values = x[rows, feature]
                        cut = np.quantile(values, rng.uniform(0.15, 0.85))
                        mask = values <= cut
                        nleft = mask.sum()
                        nright = len(rows) - nleft
                        if min(nleft, nright) < 2:
                            continue
                        difference = residual[rows[mask]].mean(0) - residual[rows[~mask]].mean(0)
                        gain = (difference @ difference) * nleft * nright / len(rows)
                        if gain > best_gain:
                            best_gain, left = gain, mask
                            columns[tree, node], cuts[tree, node] = feature, cut
                if best_gain < 0:
                    cuts[tree, node] = np.finfo(np.float32).max
                nodes.extend((rows[left], rows[~left]))
            for leaf, rows in enumerate(nodes[nleaves - 1:]):
                if len(rows):
                    leaves[tree, leaf] = residual[rows].mean(0)
                    if boosting:
                        residual[rows] -= weights[tree] * leaves[tree, leaf]
        return cls(*(torch.from_numpy(a) for a in (columns, cuts, leaves, weights)))


class StatisticalBank(nn.Module):
    names = ("additive_splines", "radial_kernel_ridge", "analogs", "extra_trees", "boosting")

    def __init__(self, tensors, forest, boost):
        super().__init__()
        for name, value in tensors.items():
            self.register_buffer(name, value)
        self.forest = TreeBank(**forest)
        self.boost = TreeBank(**boost)

    @staticmethod
    def fit(x, y):
        centers = x[torch.linspace(0, len(x)-1, min(len(x), 256), device=x.device).long()]
        kernel = torch.exp(-torch.cdist(x, centers).square() / x.shape[1])
        tensors = dict(centers=centers, kernel=solve_ridge(kernel, y, 0.0002),
                       spline=solve_ridge(spline_features(x), y, 0.02), past=x, targets=y)
        features, values = x.cpu().numpy(), y.cpu().numpy()
        return dict(tensors=tensors, forest=TreeBank.fit(features, values, False).state_dict(),
                    boost=TreeBank.fit(features, values, True).state_dict())

    def forward(self, x):
        kernel = torch.exp(-torch.cdist(x, self.centers).square() / x.shape[1])
        distance, index = torch.cdist(x, self.past).topk(min(12, len(self.past)), largest=False)
        weight = distance.clamp_min(1e-4).reciprocal()
        neighbors = (self.targets[index] * (weight / weight.sum(1, keepdim=True)).unsqueeze(-1)).sum(1)
        return torch.stack((spline_features(x) @ self.spline, kernel @ self.kernel, neighbors,
                            self.forest(x), self.boost(x)))

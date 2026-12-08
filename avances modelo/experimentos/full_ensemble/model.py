"""Ensamble con un voto por predictor y canal disponible, en unidades físicas."""

import torch
from torch import nn
from torch.nn import functional as F

from app.downscaling import model_from_checkpoint, terrain_gradients
from .generative import Generators
from .spatial import NAMES, SpatialMember
from .statistical import StatisticalBank, solve_ridge


RANK = 24
EPOCHS = 5


def clock(hours):
    phase = hours.float() * (2 * torch.pi / 24)
    return torch.stack((phase.sin(), phase.cos()), 1)


class FullEnsemble(nn.Module):
    window_size = 3

    def __init__(self, bundle):
        super().__init__()
        self.reference = nn.ModuleDict({name: model_from_checkpoint(part)
                                        for name, part in bundle["reference"].items()})
        self.statistical = StatisticalBank(**bundle["statistical"])
        for key, tensor in bundle["maps"].items():
            self.register_buffer(key, tensor)
        self.generators = Generators(50, RANK)
        self.generators.load_state_dict(bundle["generators"])
        self.spatial = nn.ModuleDict({name: SpatialMember(name, self.grid) for name in NAMES})
        self.spatial.load_state_dict(bundle["spatial"])
        self.member_names = (*self.reference.keys(), *self.statistical.names, "regression_kriging",
                             *self.generators.names, *NAMES)
        votes = len(self.member_names)
        self.register_buffer("counts", torch.tensor([votes-1, votes-1, votes, votes]))

    @property
    def grid(self):
        return self.reference["ridge"].grid

    @property
    def y_clim(self):
        return self.reference["ridge"].y_clim

    def forward(self, windows, hours):
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, benchmark=False,
                                        deterministic=True, allow_tf32=False):
            return self.predict(windows, hours)

    def predict(self, windows, hours):
        compact = self.reference["compact"]
        ridge = self.reference["ridge"]
        anomaly = windows[:, -1] - ridge.x_clim[hours]
        hour = clock(hours)
        x = torch.cat((ridge.features(anomaly, hours), hour), 1)
        base = ridge.base(anomaly, hours)
        total = sum(member(windows, hours) for member in self.reference.values())

        # Todas las ramas de coeficientes comparten una reconstrucción afín.
        coefficients = torch.cat((self.statistical(x), self.generators(x)))
        n = len(coefficients)
        decoded = (coefficients.sum(0) * self.latent_scale) @ self.basis.T + n * self.center
        correction = decoded.reshape_as(base)
        anchors = (x @ self.kriging_regression).reshape(len(x), -1, 4)
        correction = correction + (self.kriging_weights @ anchors).reshape_as(base)
        total = total + (n + 1) * base + correction * compact.y_scale

        sequence = ((windows - compact.x_mean) / compact.x_std).permute(0, 1, 4, 2, 3)
        for name, member in self.spatial.items():
            prediction = member(sequence, self.terrain, hour)
            if name == "wind_terrain":
                total = total + F.pad(base[..., 2:] + prediction * compact.y_scale[2:], (2, 0))
            else:
                total = total + base + prediction * compact.y_scale
        return total / self.counts


def fit_kriging(x, residual, device):
    # Coordenadas locales en km sobre la grilla WRF casi regular.
    yy, xx = torch.meshgrid(torch.arange(70, device=device), torch.arange(35, device=device), indexing="ij")
    coords = torch.stack((yy * 3., xx * 2.96), -1).reshape(-1, 2)
    indices = ((yy % 7 == 0) & (xx % 5 == 0)).flatten().nonzero().flatten()
    nodes = coords[indices]
    targets = residual.reshape(len(x), -1, 4)[:, indices].flatten(1)
    regression = solve_ridge(x, targets, 0.05)
    kernel = (-torch.cdist(nodes, nodes) / 18).exp()
    kernel.diagonal().add_(0.001)
    # Restricción del kriging ordinario: los pesos de cada consulta suman uno.
    system = F.pad(kernel, (0, 1, 0, 1), value=1.)
    system[-1, -1] = 0.
    cov = F.pad((-torch.cdist(nodes, coords) / 18).exp(), (0, 0, 0, 1), value=1.)
    weights = torch.linalg.solve(system, cov)[:-1].T.contiguous()
    return regression, weights


def fit_ensemble(fit, static, members, device):
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    compact = model_from_checkpoint(members["compact"]).to(device)
    ridge = model_from_checkpoint(members["ridge"]).to(device)
    windows = torch.as_tensor(fit.x[fit.indices], device=device)
    hours = torch.as_tensor(fit.hours, device=device)
    hour = clock(hours)
    with torch.no_grad():
        anomaly = windows[:, -1] - ridge.x_clim[hours]
        x = torch.cat((ridge.features(anomaly, hours), hour), 1)
        residual = (torch.as_tensor(fit.y, device=device) - ridge.base(anomaly, hours)) / compact.y_scale
        flat = residual.flatten(1)
        center = flat.mean(0)
        centered = flat - center
        _, _, vectors = torch.pca_lowrank(centered, q=RANK+8, center=False, niter=3)
        basis = vectors[:, :RANK].contiguous()
        target = centered @ basis
        scale = target.std(0).clamp_min(1e-5)
        target = target / scale
        regression, weights = fit_kriging(x, residual, device)
        gradients = torch.as_tensor(terrain_gradients(static["dem"], static["wrf_lats"],
                                                      static["wrf_lons"]), dtype=x.dtype, device=device)
        terrain = torch.cat((compact.dem, gradients.unsqueeze(0)), 1)
        sequence = ((windows - compact.x_mean) / compact.x_std).permute(0, 1, 4, 2, 3).contiguous()
    print("Ajustando regresores sobre modos WRF", flush=True)
    statistical = StatisticalBank.fit(x, target)
    generators = Generators(x.shape[1], RANK).to(device)
    generators.fit(x, target)
    models = nn.ModuleDict()
    losses = {}
    for name in NAMES:
        torch.manual_seed(0)
        model = SpatialMember(name, ridge.grid.cpu()).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        history = []
        for epoch in range(EPOCHS):
            total = torch.zeros((), device=device)
            for rows in torch.randperm(len(x), device=device).split(32):
                truth = residual[rows, ..., 2:] if name == "wind_terrain" else residual[rows]
                prediction = model(sequence[rows], terrain, hour[rows])
                loss = F.mse_loss(prediction, truth)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(rows)
            if not torch.isfinite(total):
                raise ValueError(f"Pérdida no finita en {name}.")
            history.append(float(total) / len(x))
        print(name, history[-1], flush=True)
        losses[name] = history
        models[name] = model.cpu()
    maps = dict(terrain=terrain, basis=basis, center=center, latent_scale=scale,
                kriging_regression=regression, kriging_weights=weights)
    bundle = dict(architecture="full_ensemble_v1", reference=members, statistical=statistical,
                  generators=generators.cpu().state_dict(), spatial=models.state_dict(), maps=maps)
    names = [*members, *StatisticalBank.names, "regression_kriging", *Generators.names, *NAMES]
    report = dict(members=names, channel_counts=[len(names)-1]*2 + [len(names)]*2,
                  weighting="equal per active member per channel", spatial_epochs=EPOCHS,
                  latent_rank=RANK, generative_epochs=24, draws=8, spatial_loss=losses)
    return bundle, report

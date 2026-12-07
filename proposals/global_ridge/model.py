"""Base global: el GFS interpolado y corregido, mas una regresion ridge sobre todo el campo GFS.

La base "corrected" del equipo es y_clim[h] + remap(x - x_clim[h]) y solo mira el entorno de
cada punto. Aqui se le suma una correccion lineal que usa las 884 anomalias del campo GFS
completo (17x13x4) para predecir lo que la interpolacion no explica en las 9800 salidas WRF
(70x35x4). La contraccion lleva hacia la base corregida y no hacia la climatologia, asi que
cuando el clima cambia (julio-agosto es mas seco que el entrenamiento) no arrastra la prediccion
hacia los meses humedos. Se guarda en rango reducido para que el checkpoint pese ~3 MB.

La red se entrena encima con predicciones fuera de muestra de la regresion (por bloques de
tiempo), para que aprenda a corregir errores parecidos a los que vera en datos nuevos.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from app.downscaling import GFS_SHAPE, WRF_SHAPE, DownscalingCNN

N_IN = int(np.prod(GFS_SHAPE))
N_OUT = int(np.prod(WRF_SHAPE))
OFFICIAL = np.array([25.360, 2.0652, 2.6776, 2.0876])
# Penalizacion por variable de salida (RH, T, U, V), relativa al autovalor medio del kernel.
LAMBDAS = (3.0, 1.0, 3.0, 10.0)
RANK = 64
# Correccion horaria del viento (revision externa, viento_por_hora.py): 32 modos y penalizacion 0,25.
HOURLY_MODES = 32
HOURLY_PENALTY = 0.25
# Tensores que se guardan en float16: los pesos aprendidos y los factores de las regresiones.
# Las climatologias, medias y escalas quedan en float32 (T ronda 280 K y perderia precision).
HALF_BUFFERS = ("ridge_p", "ridge_q", "h_proj", "h_adjust", "h_coef", "g_proj")


def fit_lowrank(a, target, lambdas=LAMBDAS, rank=RANK):
    """Ridge de a (n, 884) a target (n, 9800) y su mejor aproximacion de rango `rank`.

    El rango se reduce sobre los valores ajustados, medidos en unidades de las constantes
    oficiales, para no favorecer a RH por tener numeros mas grandes.
    """
    n, f = a.shape
    var = np.arange(target.shape[1]) % 4
    gram = a.T @ a / f
    mean_eig = np.trace(gram) / n
    evals, evecs = np.linalg.eigh(gram)
    proj = evecs.T @ (a.T @ target) / f
    penalty = np.asarray(lambdas, dtype=np.float64)[var] * mean_eig
    weights_eig = proj / (evals[:, None] + penalty[None, :])
    weights = evecs @ weights_eig
    unit = 1.0 / OFFICIAL[var]
    fitted = np.sqrt(np.clip(evals * f, 0, None))[:, None] * weights_eig * unit
    _, _, vt = np.linalg.svd(fitted, full_matrices=False)
    vt = vt[:rank]
    return (weights * unit) @ vt.T, vt / unit


def fit_global_ridge(x, y, hours, x_clim, y_clim, delta, chunks=5, lambdas=LAMBDAS, rank=RANK):
    """Ajusta la correccion global con las filas de ajuste (en orden temporal).

    delta es remap(x - x_clim[h]) en la grilla WRF, la parte que ya pone la base corrected.
    Devuelve la escala de entrada (4,), los factores p (884, r) y q (r, 9800), y la
    correccion predicha fuera de muestra para cada fila (n, 70, 35, 4).
    """
    anomaly = np.asarray(x, dtype=np.float64) - x_clim[hours]
    scale = np.sqrt(np.square(anomaly).mean(axis=(0, 1, 2)))
    if np.any(scale <= 0):
        raise ValueError("Anomalias GFS nulas en el ajuste.")
    a = (anomaly / scale).reshape(len(x), -1)
    target = (np.asarray(y, dtype=np.float64) - y_clim[hours] - delta).reshape(len(x), -1)
    p, q = fit_lowrank(a, target, lambdas, rank)
    oof = np.empty(target.shape, dtype=np.float32)
    edges = np.linspace(0, len(x), chunks + 1).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        keep = np.ones(len(x), dtype=bool)
        keep[lo:hi] = False
        p_k, q_k = fit_lowrank(a[keep], target[keep], lambdas, rank)
        oof[lo:hi] = a[lo:hi] @ p_k @ q_k
    return scale, p, q, oof.reshape(len(x), *WRF_SHAPE)


def hour_features(z, hours):
    """Controles (modos y hora en one-hot) e interacciones modo x seno/coseno de la hora."""
    phase = hours.to(z.dtype) * (2 * torch.pi / 24)
    controls = torch.cat((z, F.one_hot(hours.long(), 24).to(z.dtype)), dim=1)
    interactions = torch.cat((z * phase.sin()[:, None], z * phase.cos()[:, None]), dim=1)
    return controls, interactions


def principal_modes(x, hours, clim, modes):
    """Escala por variable y proyeccion a los `modes` modos principales blanqueados."""
    anomaly = x - clim[hours]
    scale = anomaly.square().mean(dim=(0, 1, 2)).sqrt()
    a = (anomaly / scale).flatten(1)
    eig, vectors = torch.linalg.eigh(a.T @ a / len(a))
    return scale, vectors[:, -modes:] / eig[-modes:].clamp_min(1e-6).sqrt()


@torch.no_grad()
def fit_hourly_wind(x, y, hours, remap, modes=HOURLY_MODES, penalty=HOURLY_PENALTY):
    """Correccion de U y V por la interaccion entre el estado GFS y la fase del dia.

    Con las filas de ajuste: climatologia y escala GFS, modos principales blanqueados, e
    interacciones modo x seno/coseno de la hora sin la parte que ya explican la hora y los
    modos por separado. Una ridge lleva esas interacciones al residuo de la base corrected en
    U y V. Reproduce la prueba de la revision externa (viento_por_hora.py).
    remap: funcion (n, 17, 13, c) -> (n, 70, 35, c).
    """
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(y), dtype=torch.float64)
    hours = torch.as_tensor(np.asarray(hours), dtype=torch.long)
    clim = torch.stack([x[hours == h].mean(0) for h in range(24)])
    scale, projection = principal_modes(x, hours, clim, modes)
    controls, inter = hour_features(((x - clim[hours]) / scale).flatten(1) @ projection, hours)
    adjust = torch.linalg.lstsq(controls, inter).solution
    resid = inter - controls @ adjust
    wind = y[..., 2:]
    wind_clim = torch.stack([wind[hours == h].mean(0) for h in range(24)])
    target = wind - wind_clim[hours] - remap((x - clim[hours])[..., 2:].float()).double()
    gram = resid.T @ resid
    gram.diagonal().add_(len(resid) * penalty)
    coef = torch.linalg.solve(gram, resid.T @ target.flatten(1))
    return {"clim": clim.float(), "scale": scale.float(), "projection": projection.float(),
            "adjust": adjust.float(), "coef": coef.float()}


def apply_hourly_wind(params, x, hours):
    """Correccion (n, 70, 35, 2) de U y V con los parametros de fit_hourly_wind."""
    z = ((x - params["clim"][hours]) / params["scale"]).flatten(1) @ params["projection"]
    controls, inter = hour_features(z, hours)
    return ((inter - controls @ params["adjust"]) @ params["coef"]).view(len(x), *WRF_SHAPE[:2], 2)


def conv_block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.GELU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.GELU())


class DeepUNetDecoder(nn.Module):
    """U-Net de 4 niveles en la grilla WRF (70x35, 35x18, 18x9, 9x5).

    El nivel mas grueso ve casi todo el dominio, como la regresion global, pero de forma no
    lineal; los saltos conservan el detalle fino del terreno.
    """

    def __init__(self, inputs, width, levels=3):
        super().__init__()
        channels = [width * min(2 ** i, 4) for i in range(levels + 1)]
        self.down = nn.ModuleList()
        previous = inputs
        for count in channels:
            self.down.append(conv_block(previous, count))
            previous = count
        self.up = nn.ModuleList(conv_block(channels[i + 1] + channels[i], channels[i])
                                for i in reversed(range(levels)))
        self.output = nn.Conv2d(channels[0], 4, 1)

    def forward(self, x):
        skips = []
        for level, block in enumerate(self.down):
            if level:
                x = F.avg_pool2d(x, 2, ceil_mode=True)
            x = block(x)
            skips.append(x)
        for block, skip in zip(self.up, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return self.output(x)


def build_decoder(architecture, inputs, width):
    if architecture == "deep_unet":
        decoder = DeepUNetDecoder(inputs, width)
        head = decoder.output
    elif architecture == "residual_unet":
        from proposals.residual_unet.model import ResidualUNetDecoder

        decoder = ResidualUNetDecoder(inputs, width)
        head = decoder.output
    else:
        decoder = nn.Sequential(
            nn.Conv2d(inputs, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, 4, 1),
        )
        head = decoder[-1]
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return decoder


class DeepCNN(DownscalingCNN):
    """La CNN del equipo (base corrected) con el decodificador U-Net profundo."""

    def __init__(self, width=32, window_size=3):
        super().__init__(width, "corrected", True, architecture="cnn", window_size=window_size)
        self.architecture = "deep_unet"
        self.decoder = build_decoder("deep_unet", width + 8 + 1, width)


class RidgeCNN(DownscalingCNN):
    """CNN que usa la regresion global como base (ridge_base) y/o como entrada (ridge_input)."""

    def __init__(self, width=32, architecture="cnn", rank=RANK, ridge_input=False, window_size=3,
                 ridge_base=True):
        if architecture not in ("cnn", "residual_unet", "deep_unet"):
            raise ValueError("RidgeCNN admite cnn, residual_unet o deep_unet.")
        if not (ridge_base or ridge_input):
            raise ValueError("Sin base ni entrada global la regresion no se usa.")
        super().__init__(width, "corrected", True,
                         architecture="cnn" if architecture == "deep_unet" else architecture,
                         window_size=window_size)
        self.architecture = architecture
        self.rank = rank
        self.ridge_input = ridge_input
        self.ridge_base = ridge_base
        self.register_buffer("ridge_scale", torch.ones(4))
        self.register_buffer("ridge_p", torch.zeros(N_IN, rank))
        self.register_buffer("ridge_q", torch.zeros(rank, N_OUT))
        if ridge_input or architecture == "deep_unet":
            # Con ridge_input la red tambien ve la prediccion global (normalizada) como 4 canales.
            self.decoder = build_decoder(architecture, width + 8 + 1 + 4 * ridge_input, width)

    @torch.no_grad()
    def set_ridge(self, scale, p, q):
        for name, value in (("ridge_scale", scale), ("ridge_p", p), ("ridge_q", q)):
            buffer = getattr(self, name)
            buffer.copy_(torch.as_tensor(value, dtype=buffer.dtype, device=buffer.device))

    def ridge_correction(self, x, hours):
        a = ((x - self.x_clim[hours]) / self.ridge_scale).reshape(len(x), -1)
        return (a @ self.ridge_p @ self.ridge_q).view(len(x), *WRF_SHAPE)

    def forward(self, windows, hours, correction=None):
        batch = len(windows)
        x = (windows - self.x_mean) / self.x_std
        x = x.permute(0, 1, 4, 2, 3).reshape(batch, 4 * self.window_size, *GFS_SHAPE[:2])
        phase = 2 * torch.pi * hours.float() / 24
        time = torch.stack((phase.sin(), phase.cos()), dim=1)[..., None, None]
        time = time.expand(-1, -1, *GFS_SHAPE[:2])
        features = self.remap(self.encoder(torch.cat((x, time), dim=1)))
        current = windows[:, -1]
        if correction is None:
            correction = self.ridge_correction(current, hours)
        interpolated = self.remapped_anomaly(current, hours)
        global_anomaly = interpolated + correction
        inputs = [features, self.dem.expand(batch, -1, -1, -1),
                  self.static_maps.expand(batch, -1, -1, -1)]
        if self.ridge_input:
            inputs.append((global_anomaly / self.y_scale).permute(0, 3, 1, 2))
        out = self.decoder(torch.cat(inputs, dim=1))
        anomaly = global_anomaly if self.ridge_base else interpolated
        return self.y_clim[hours] + anomaly + self.y_scale * out.float().permute(0, 2, 3, 1)


class RidgeHourCNN(RidgeCNN):
    """Regresion global (con su climatologia) mas la correccion horaria de U y V."""

    def __init__(self, width=8, architecture="cnn", rank=RANK, ridge_input=False, window_size=3,
                 ridge_base=True, modes=HOURLY_MODES):
        super().__init__(width, architecture, rank, ridge_input, window_size, ridge_base)
        self.modes = modes
        self.register_buffer("h_clim", torch.zeros(24, *GFS_SHAPE))
        self.register_buffer("h_scale", torch.ones(4))
        self.register_buffer("h_proj", torch.zeros(N_IN, modes))
        self.register_buffer("h_adjust", torch.zeros(modes + 24, 2 * modes))
        self.register_buffer("h_coef", torch.zeros(2 * modes, N_OUT // 2))

    @torch.no_grad()
    def set_hourly(self, params):
        for name, key in (("h_clim", "clim"), ("h_scale", "scale"), ("h_proj", "projection"),
                          ("h_adjust", "adjust"), ("h_coef", "coef")):
            getattr(self, name).copy_(torch.as_tensor(params[key]))

    def hourly(self, x, hours):
        return apply_hourly_wind({"clim": self.h_clim, "scale": self.h_scale, "projection": self.h_proj,
                                  "adjust": self.h_adjust, "coef": self.h_coef}, x, hours)

    def forward(self, windows, hours, correction=None):
        out = super().forward(windows, hours, correction)
        return torch.cat((out[..., :2], out[..., 2:] + self.hourly(windows[:, -1], hours)), dim=-1)


class GlobalCNN(DownscalingCNN):
    """CNN del equipo con una rama global: los modos GFS y la fase del dia modulan el decodificador.

    Un MLP pequeno recibe los modos principales de la anomalia GFS y el seno/coseno de la hora y
    produce una escala y un desplazamiento por canal (FiLM) para las caracteristicas del
    decodificador antes de la cabeza. Empieza en cero, asi que al inicio es la CNN normal. La
    modulacion esta acotada con tanh y los modos con un recorte, para no extrapolar sin control
    en la estacion seca.
    """

    def __init__(self, width=96, window_size=3, modes=HOURLY_MODES, hidden=32):
        super().__init__(width, "corrected", True, architecture="cnn", window_size=window_size)
        self.architecture = "global_cnn"
        self.modes = modes
        self.hidden = hidden
        self.register_buffer("g_scale", torch.ones(4))
        self.register_buffer("g_proj", torch.zeros(N_IN, modes))
        self.film = nn.Sequential(nn.Linear(modes + 2, hidden), nn.GELU(), nn.Linear(hidden, 2 * width))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    @torch.no_grad()
    def set_modes(self, x, hours):
        """Modos de las anomalias GFS del ajuste; usa la x_clim ya calculada en set_preprocessing."""
        x = torch.as_tensor(np.asarray(x), dtype=torch.float64)
        hours = torch.as_tensor(np.asarray(hours), dtype=torch.long)
        scale, projection = principal_modes(x, hours, self.x_clim.detach().cpu().double(), self.modes)
        self.g_scale.copy_(scale.float())
        self.g_proj.copy_(projection.float())

    def forward(self, windows, hours):
        batch = len(windows)
        x = (windows - self.x_mean) / self.x_std
        x = x.permute(0, 1, 4, 2, 3).reshape(batch, 4 * self.window_size, *GFS_SHAPE[:2])
        phase = 2 * torch.pi * hours.float() / 24
        cycle = torch.stack((phase.sin(), phase.cos()), dim=1)
        time = cycle[..., None, None].expand(-1, -1, *GFS_SHAPE[:2])
        features = self.remap(self.encoder(torch.cat((x, time), dim=1)))
        inputs = torch.cat((features, self.dem.expand(batch, -1, -1, -1),
                            self.static_maps.expand(batch, -1, -1, -1)), dim=1)
        hidden = self.decoder[:-1](inputs)
        z = ((windows[:, -1] - self.x_clim[hours]) / self.g_scale).flatten(1) @ self.g_proj
        gamma, beta = torch.tanh(self.film(torch.cat((z.clamp(-5, 5), cycle), dim=1))).chunk(2, dim=1)
        hidden = hidden * (1 + gamma[..., None, None]) + beta[..., None, None]
        correction = self.decoder[-1](hidden)
        reference = self.reference(windows[:, -1], hours, "corrected")
        return reference + self.y_scale * correction.float().permute(0, 2, 3, 1)


def half_names(model):
    names = {name for name, _ in model.named_parameters()}
    names.update(name for name, _ in model.named_buffers() if name.split(".")[-1] in HALF_BUFFERS)
    return names


@torch.no_grad()
def round_to_half(model):
    """Redondea en el lugar a precision float16 lo que se guarda en float16.

    Asi la prediccion del submission sale exactamente de los pesos guardados que carga la app.
    """
    names = half_names(model)
    for name, tensor in model.state_dict().items():
        if name in names and tensor.is_floating_point():
            tensor.copy_(tensor.half().float())
    return model


def checkpoint(model, offsets=(-2, -1, 0), half=False):
    """Diccionario para torch.save, legible por load_model de este modulo.

    offsets son las horas relativas de la ventana GFS; la ultima siempre es la hora predicha.
    """
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if half:
        names = half_names(model)
        state = {k: v.half() if k in names and v.is_floating_point() else v for k, v in state.items()}
    common = {"width": model.width, "architecture": model.architecture,
              "slopes": False, "upslope_wind": False, "window_size": model.window_size,
              "offsets": list(offsets), "state_dict": state}
    if isinstance(model, RidgeCNN):
        extra = {"hourly": True, "modes": model.modes} if isinstance(model, RidgeHourCNN) else {}
        return {**common, "base": "ridge", "rank": model.rank, "ridge_input": model.ridge_input,
                "ridge_base": model.ridge_base, **extra}
    if isinstance(model, GlobalCNN):
        return {**common, "base": model.base, "modes": model.modes, "hidden": model.hidden}
    return {**common, "base": model.base}


def load_model(path, device="cpu"):
    """Carga checkpoints con base ridge y, si no lo son, delega en app.downscaling."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("base") == "ridge":
        args = (data["width"], data["architecture"], data["rank"], data.get("ridge_input", False),
                data.get("window_size", 3), data.get("ridge_base", True))
        model = RidgeHourCNN(*args, modes=data["modes"]) if data.get("hourly") else RidgeCNN(*args)
    elif data.get("architecture") == "global_cnn":
        model = GlobalCNN(data["width"], data.get("window_size", 3), data["modes"], data["hidden"])
    elif data.get("architecture") == "deep_unet":
        model = DeepCNN(data["width"], data.get("window_size", 3))
    else:
        from app.downscaling import load_model as load_base

        model = load_base(path, device)
        model.offsets = tuple(data.get("offsets", (-2, -1, 0)))
        return model
    model.load_state_dict(data["state_dict"])
    model.offsets = tuple(data.get("offsets", (-2, -1, 0)))
    return model.to(device).eval()

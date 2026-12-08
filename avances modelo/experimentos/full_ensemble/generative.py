"""Distribuciones condicionales sobre los coeficientes de residuos WRF."""

import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                         nn.Linear(64, outputs))


class ConditionalFlow(nn.Module):
    def __init__(self, context, rank):
        super().__init__()
        self.layers = nn.ModuleList(mlp(context + rank // 2, rank) for _ in range(4))

    def transform(self, value, context, inverse=False):
        determinant = value.new_zeros(len(value))
        indices = reversed(range(len(self.layers))) if inverse else range(len(self.layers))
        for i in indices:
            left, right = value.chunk(2, -1)
            fixed, changed = (right, left) if i % 2 else (left, right)
            shift, log_scale = self.layers[i](torch.cat((context, fixed), -1)).chunk(2, -1)
            log_scale = log_scale.tanh()
            if inverse:
                changed = (changed - shift) * (-log_scale).exp()
                determinant -= log_scale.sum(1)
            else:
                changed = changed * log_scale.exp() + shift
                determinant += log_scale.sum(1)
            value = torch.cat((changed, fixed) if i % 2 else (fixed, changed), -1)
        return value, determinant


class Generators(nn.Module):
    names = ("conditional_gan", "residual_diffusion", "conditional_flow")

    def __init__(self, context, rank):
        super().__init__()
        self.gan = mlp(context + rank, rank)
        self.mean = mlp(context, rank)
        self.denoise = mlp(context + rank + 1, rank)
        self.flow = ConditionalFlow(context, rank)
        noise = torch.randn(4, rank, generator=torch.Generator().manual_seed(104))
        self.register_buffer("noise", torch.cat((noise, -noise)))
        # Cosine noise schedule with an almost pure-noise terminal state.
        t = torch.arange(1, 17, dtype=torch.float32) / 16
        self.register_buffer("alpha", (t * torch.pi / 2).cos().square().clamp_min(0.001))

    def fit(self, context, target, epochs=24):
        rank = target.shape[1]
        disc = mlp(context.shape[1] + rank, 1).to(target.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        adversary = torch.optim.Adam(disc.parameters(), lr=0.001)
        for _ in range(epochs):
            for rows in torch.randperm(len(target), device=target.device).split(128):
                x, y = context[rows], target[rows]
                noise = torch.randn_like(y)
                sample = self.gan(torch.cat((x, noise), 1))
                real = disc(torch.cat((x, y), 1))
                fake = disc(torch.cat((x, sample.detach()), 1))
                adversary.zero_grad()
                (F.softplus(-real).mean() + F.softplus(fake).mean()).backward()
                adversary.step()
                gan_loss = F.softplus(-disc(torch.cat((x, sample), 1))).mean() + F.mse_loss(sample, y)
                mean = self.mean(x)
                step = torch.randint(len(self.alpha), (len(x),), device=x.device)
                alpha = self.alpha[step, None]
                noisy = alpha.sqrt() * (y - mean.detach()) + (1 - alpha).sqrt() * noise
                eps = self.denoise(torch.cat((x, noisy, step[:, None] / (len(self.alpha)-1)), 1))
                latent, logdet = self.flow.transform(y, x, inverse=True)
                nll = (0.5 * latent.square().sum(1) - logdet).mean() / rank
                loss = gan_loss + F.mse_loss(mean, y) + F.mse_loss(eps, noise) + nll
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        if not torch.isfinite(loss):
            raise ValueError("Pérdida generativa no finita.")

    def forward(self, x):
        draws = len(self.noise)
        context = x.repeat_interleave(draws, 0)
        noise = self.noise.repeat(len(x), 1)
        gan = self.gan(torch.cat((context, noise), 1))
        flow, _ = self.flow.transform(noise, context)
        residual = noise
        for step in reversed(range(len(self.alpha))):
            alpha = self.alpha[step]
            time = residual.new_full((len(context), 1), step / (len(self.alpha) - 1))
            eps = self.denoise(torch.cat((context, residual, time), 1))
            clean = (residual - (1 - alpha).sqrt() * eps) / alpha.sqrt()
            prev = self.alpha[step - 1] if step else alpha.new_ones(())
            residual = prev.sqrt() * clean + (1 - prev).sqrt() * eps
        diffusion = self.mean(context) + residual
        return torch.stack([sample.reshape(len(x), draws, -1).mean(1) for sample in (gan, diffusion, flow)])

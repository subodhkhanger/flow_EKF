from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.net(x)


class _ConditionalAffineCoupling(nn.Module):
    def __init__(
        self,
        state_dim: int,
        context_dim: int,
        mask: torch.Tensor,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.register_buffer("mask", mask)
        input_dim = state_dim + context_dim
        self.scale_net = _MLP(input_dim, hidden_dim, state_dim)
        self.translate_net = _MLP(input_dim, hidden_dim, state_dim)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        masked_x = x * self.mask
        net_input = torch.cat([masked_x, context], dim=-1)
        log_s = self.scale_net(net_input) * (1.0 - self.mask)
        log_s = torch.tanh(log_s)  # keep scale bounded
        t = self.translate_net(net_input) * (1.0 - self.mask)
        y = masked_x + (1.0 - self.mask) * (x * torch.exp(log_s) + t)
        log_det = torch.sum(log_s, dim=-1)
        return y, log_det

    def inverse(
        self, y: torch.Tensor, context: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        masked_y = y * self.mask
        net_input = torch.cat([masked_y, context], dim=-1)
        log_s = self.scale_net(net_input) * (1.0 - self.mask)
        log_s = torch.tanh(log_s)
        t = self.translate_net(net_input) * (1.0 - self.mask)
        x = masked_y + (1.0 - self.mask) * (y - t) * torch.exp(-log_s)
        log_det = -torch.sum(log_s, dim=-1)
        return x, log_det


class _ConditionalRealNVP(nn.Module):
    def __init__(
        self,
        state_dim: int,
        context_dim: int,
        hidden_dim: int = 64,
        num_coupling_layers: int = 6,
    ) -> None:
        super().__init__()
        masks = []
        base_mask = torch.tensor(
            [0, 1] * (state_dim // 2) + [0] * (state_dim % 2), dtype=torch.float32
        )
        for i in range(num_coupling_layers):
            masks.append(
                torch.roll(base_mask, shifts=i % state_dim)
                if state_dim > 1
                else torch.ones_like(base_mask)
            )
        self.layers = nn.ModuleList(
            [
                _ConditionalAffineCoupling(state_dim, context_dim, mask, hidden_dim)
                for mask in masks
            ]
        )
        self.state_dim = state_dim

    def fwd(
        self, z: torch.Tensor, context: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        log_det_total = torch.zeros(z.shape[0], device=z.device)
        out = z
        for layer in self.layers:
            out, log_det = layer(out, context)
            log_det_total = log_det_total + log_det
        return out, log_det_total

    def inv(
        self, x: torch.Tensor, context: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        log_det_total = torch.zeros(x.shape[0], device=x.device)
        out = x
        for layer in reversed(self.layers):
            out, log_det = layer.inverse(out, context)
            log_det_total = log_det_total + log_det
        return out, log_det_total


class _FlowDataset(Dataset):
    def __init__(self, states: np.ndarray, contexts: np.ndarray) -> None:
        self.states = torch.from_numpy(states.astype(np.float32))
        self.contexts = torch.from_numpy(contexts.astype(np.float32))

    def __len__(self) -> int:
        return self.states.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.states[idx], self.contexts[idx]


@dataclass
class FlowConfig:
    state_dim: int
    context_dim: int
    hidden_dim: int = 128
    num_coupling_layers: int = 6
    lr: float = 1e-3
    batch_size: int = 256
    device: str = "cpu"
    state_mean: Optional[np.ndarray] = None
    state_std: Optional[np.ndarray] = None
    context_mean: Optional[np.ndarray] = None
    context_std: Optional[np.ndarray] = None


class FlowBasedFilter:
    """Flow-based state estimator trained offline."""

    def __init__(self, config: FlowConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.flow = _ConditionalRealNVP(
            config.state_dim,
            config.context_dim,
            hidden_dim=config.hidden_dim,
            num_coupling_layers=config.num_coupling_layers,
        ).to(self.device)
        self.base_dist = torch.distributions.MultivariateNormal(
            torch.zeros(config.state_dim, device=self.device),
            torch.eye(config.state_dim, device=self.device),
        )
        self._state_mean: Optional[torch.Tensor] = None
        self._state_std: Optional[torch.Tensor] = None
        self._context_mean: Optional[torch.Tensor] = None
        self._context_std: Optional[torch.Tensor] = None
        self._log_state_std_sum: Optional[torch.Tensor] = None

        if config.state_mean is not None and config.state_std is not None:
            state_mean = np.asarray(config.state_mean, dtype=np.float32)
            state_std = np.asarray(config.state_std, dtype=np.float32)
            self._state_mean = torch.from_numpy(state_mean).to(self.device)
            self._state_std = torch.from_numpy(state_std).to(self.device)
            self._state_std = torch.clamp(self._state_std, min=1e-4)
            self._log_state_std_sum = torch.log(self._state_std).sum()

        if config.context_mean is not None and config.context_std is not None:
            context_mean = np.asarray(config.context_mean, dtype=np.float32)
            context_std = np.asarray(config.context_std, dtype=np.float32)
            self._context_mean = torch.from_numpy(context_mean).to(self.device)
            self._context_std = torch.from_numpy(context_std).to(self.device)
            self._context_std = torch.clamp(self._context_std, min=1e-4)

    def _build_loader(self, states: np.ndarray, contexts: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = _FlowDataset(states, contexts)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            drop_last=shuffle,
        )

    def _normalize_states(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._state_mean is None or self._state_std is None:
            return tensor
        return (tensor - self._state_mean) / self._state_std

    def _denormalize_states(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._state_mean is None or self._state_std is None:
            return tensor
        return tensor * self._state_std + self._state_mean

    def _normalize_context(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._context_mean is None or self._context_std is None:
            return tensor
        return (tensor - self._context_mean) / self._context_std

    def fit(
        self,
        states: np.ndarray,
        contexts: np.ndarray,
        epochs: int = 50,
    ) -> None:
        loader = self._build_loader(states, contexts, shuffle=True)
        optimizer = torch.optim.Adam(self.flow.parameters(), lr=self.config.lr)

        self.flow.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_states, batch_context in loader:
                batch_states = batch_states.to(self.device)
                batch_context = batch_context.to(self.device)
                batch_states = self._normalize_states(batch_states)
                batch_context = self._normalize_context(batch_context)

                z, log_det = self.flow.inv(batch_states, batch_context)
                log_prob = self.base_dist.log_prob(z) + log_det
                loss = -log_prob.mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * batch_states.size(0)

            epoch_loss /= len(loader.dataset)
            # Provide lightweight progress feedback when running interactively
            print(f"[Flow] epoch={epoch+1:03d} loss={epoch_loss:.4f}")

    def log_prob(self, states: np.ndarray, contexts: np.ndarray) -> np.ndarray:
        self.flow.eval()
        with torch.no_grad():
            state_t = torch.from_numpy(states.astype(np.float32)).to(self.device)
            context_t = torch.from_numpy(contexts.astype(np.float32)).to(self.device)
            state_t = self._normalize_states(state_t)
            context_t = self._normalize_context(context_t)
            z, log_det = self.flow.inv(state_t, context_t)
            log_prob = self.base_dist.log_prob(z) + log_det
            if self._log_state_std_sum is not None:
                log_prob = log_prob - self._log_state_std_sum
        return log_prob.cpu().numpy()

    def sample(
        self, context: np.ndarray, num_samples: int = 256
    ) -> np.ndarray:
        self.flow.eval()
        with torch.no_grad():
            context_t = torch.from_numpy(context.astype(np.float32)).to(self.device)
            context_t = context_t.unsqueeze(0).expand(num_samples, -1)
            context_t = self._normalize_context(context_t)
            z = self.base_dist.sample((num_samples,))
            samples, _ = self.flow.fwd(z, context_t)
            samples = self._denormalize_states(samples)
        return samples.cpu().numpy()

    def posterior_statistics(
        self,
        prior_mean: np.ndarray,
        measurement: np.ndarray,
        num_samples: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray]:
        context = np.concatenate([prior_mean, measurement], axis=-1)
        samples = self.sample(context, num_samples=num_samples)
        mean = samples.mean(axis=0)
        cov = np.cov(samples, rowvar=False)
        cov = np.atleast_2d(cov)
        if cov.shape[0] == cov.shape[1]:
            cov = cov + np.eye(cov.shape[0]) * 1e-6
        return mean, cov

    def save(self, path: str) -> None:
        config_dict = asdict(self.config)
        for key in ("state_mean", "state_std", "context_mean", "context_std"):
            if config_dict.get(key) is not None:
                config_dict[key] = np.asarray(config_dict[key], dtype=np.float32).tolist()
        payload = {
            "config": config_dict,
            "state_dict": self.flow.state_dict(),
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "FlowBasedFilter":
        load_kwargs = {"map_location": device or "cpu"}
        try:
            payload = torch.load(path, weights_only=False, **load_kwargs)
        except TypeError:
            payload = torch.load(path, **load_kwargs)
        config_payload = dict(payload["config"])
        for key in ("state_mean", "state_std", "context_mean", "context_std"):
            config_payload.setdefault(key, None)
            if isinstance(config_payload[key], list):
                config_payload[key] = np.asarray(config_payload[key], dtype=np.float32)
        cfg = FlowConfig(**config_payload)
        if device:
            cfg.device = device
        model = cls(cfg)
        model.flow.load_state_dict(payload["state_dict"])
        model.flow.to(model.device)
        return model

"""The pretraining lane's causal encoders, as the Sepsis repo runs them.

A copy of Forge's ``services/sepsis/pretrain/model.py`` (the inputs, the three encoders, the heads and the
fingerprint) and of its ``schema.Scaler``, unchanged, so a checkpoint the lane wrote loads here with every
parameter name and shape checked. A checkpoint also records the model's logits on a fixed input
(``fingerprint``); ``sequence.load_pretrained`` refuses one whose logits this copy does not reproduce. Edit
these classes in Forge first, then copy them here.

INPUTS. At hour t, for each of YAIB's 48 variables the encoder sees the last value it was shown (carried
forward, 0 = the training stays' median if none yet), whether one was measured this hour, and the hours since
one last was (capped at 48, scaled to 0-1); then the 4 statics with a missing flag each, and log(1 + hour).
Every encoder's output at hour t depends only on hours 0..t.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from backend.ml.yaib.cohort import DYNAMIC, STATIC

SCHEMA = "yaib-48+4/1"
D = len(DYNAMIC)
NS = len(STATIC)
DELTA_CAP = 48.0
N_FEATURES = 3 * D + 2 * NS + 1
ARCHS = ("gru", "tcn", "transformer")


def featurize(values: torch.Tensor, static: torch.Tensor, visible: torch.Tensor, hours: torch.Tensor):
    """``values`` [B, T, D] standardized with NaN where unmeasured or padding; ``visible`` [B, T, D]
    which measured values the encoder is shown; ``static`` [B, NS] with NaN; ``hours`` [B, T]."""
    b, t_len, d = values.shape
    t = torch.arange(t_len, device=values.device).view(1, t_len, 1).expand(b, t_len, d)
    last = torch.cummax(torch.where(visible, t, torch.full_like(t, -1)), dim=1).values
    seen = last >= 0
    shown = torch.nan_to_num(values, nan=0.0)
    carried = torch.gather(shown, 1, last.clamp(min=0)) * seen
    since = torch.where(seen, (t - last).float(), torch.full_like(carried, DELTA_CAP))
    since = since.clamp(max=DELTA_CAP) / DELTA_CAP
    s_missing = torch.isnan(static).float()
    s = torch.nan_to_num(static, nan=0.0)
    s = torch.cat([s, s_missing], dim=-1).unsqueeze(1).expand(b, t_len, 2 * NS)
    clock = (torch.log1p(hours.clamp(min=0)) / math.log1p(1000.0)).unsqueeze(-1)
    return torch.cat([carried, visible.float(), since, s, clock], dim=-1)


class GRUEncoder(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.gru(self.proj(x))[0])


class _CausalConv(nn.Module):
    def __init__(self, channels: int, kernel: int, dilation: int):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel, dilation=dilation)

    def forward(self, x):  # [B, H, T]
        return self.conv(F.pad(x, (self.pad, 0)))


class _TCNBlock(nn.Module):
    def __init__(self, hidden: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.conv1 = _CausalConv(hidden, kernel, dilation)
        self.conv2 = _CausalConv(hidden, kernel, dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B, T, H]
        y = self.norm(x).transpose(1, 2)
        y = self.conv2(F.gelu(self.conv1(y)))
        return x + self.drop(F.gelu(y)).transpose(1, 2)


class TCNEncoder(nn.Module):
    """Dilations 1, 2, 4, ...: ``layers`` blocks of kernel k see 1 + 2(k-1)(2^layers - 1) hours."""

    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float, kernel: int):
        super().__init__()
        self.proj = nn.Linear(n_in, hidden)
        self.blocks = nn.ModuleList(_TCNBlock(hidden, kernel, 2**i, dropout) for i in range(layers))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x):
        h = self.proj(x)
        for block in self.blocks:
            h = block(h)
        return self.norm(h)


def _sinusoid(t_len: int, dim: int, device) -> torch.Tensor:
    position = torch.arange(t_len, device=device, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    out = torch.zeros(t_len, dim, device=device)
    out[:, 0::2] = torch.sin(position * freq)
    out[:, 1::2] = torch.cos(position * freq[: dim // 2])
    return out


class TransformerEncoder(nn.Module):
    """Pre-norm transformer, each hour attending to itself and at most ``context`` - 1 hours before it."""

    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float, heads: int, context: int):
        super().__init__()
        self.context = context
        self.proj = nn.Linear(n_in, hidden)
        layer = nn.TransformerEncoderLayer(
            hidden, heads, 2 * hidden, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x):
        t_len = x.shape[1]
        h = self.proj(x) + _sinusoid(t_len, self.proj.out_features, x.device)
        i = torch.arange(t_len, device=x.device)
        blocked = (i.view(1, -1) > i.view(-1, 1)) | (i.view(-1, 1) - i.view(1, -1) >= self.context)
        return self.norm(self.encoder(h, mask=blocked))


ARCH_KEYS = ("arch", "hidden", "layers", "dropout", "kernel", "heads", "context")


class SeqModel(nn.Module):
    """An encoder, the three pretraining heads and the hourly sepsis head."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = {k: config[k] for k in ARCH_KEYS}
        arch, hidden, layers, dropout = config["arch"], config["hidden"], config["layers"], config["dropout"]
        if arch == "gru":
            self.encoder = GRUEncoder(N_FEATURES, hidden, layers, dropout)
        elif arch == "tcn":
            self.encoder = TCNEncoder(N_FEATURES, hidden, layers, dropout, config["kernel"])
        elif arch == "transformer":
            self.encoder = TransformerEncoder(
                N_FEATURES, hidden, layers, dropout, config["heads"], config["context"]
            )
        else:
            raise ValueError(f"arch must be one of {ARCHS}, not {arch!r}")
        self.recon = nn.Linear(hidden, D)
        self.forecast = nn.Linear(hidden, D)
        self.measure = nn.Linear(hidden, D)
        self.sepsis = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def encode(self, values, static, visible, hours):
        return self.encoder(featurize(values, static, visible, hours))

    def risk(self, values, static, hours):
        """The hourly sepsis logit, with every measured value visible."""
        h = self.encode(values, static, ~torch.isnan(values), hours)
        return self.sepsis(h).squeeze(-1)

    def encoder_parameters(self):
        return list(self.encoder.parameters())

    def head_parameters(self):
        return list(self.sepsis.parameters())


def probe_input():
    """A fixed batch built by arithmetic alone (no random generator, so every torch and numpy version builds the
    same one): 2 stays, the second padded after hour 20; about a fifth of the values measured; one static missing."""
    b, t_len = 2, 30
    i = torch.arange(b, dtype=torch.float64).view(b, 1, 1)
    t = torch.arange(t_len, dtype=torch.float64).view(1, t_len, 1)
    j = torch.arange(D, dtype=torch.float64).view(1, 1, D)
    values = torch.sin(0.7 * t + 0.3 * j + 1.1 * i) * 1.5
    measured = ((7 * i + 3 * j + t).long() % 5) == 0
    values = torch.where(measured, values, torch.full_like(values, float("nan")))
    values[1, 20:] = float("nan")
    static = torch.cos(torch.arange(b * NS, dtype=torch.float64).view(b, NS))
    static[0, 2] = float("nan")
    hours = t.view(1, t_len).expand(b, t_len).clone()
    return values.float(), static.float(), hours.float()


def fingerprint(model: SeqModel) -> list:
    """The model's hourly sepsis logits on ``probe_input``, in eval mode: a copy of these encoders elsewhere (the
    Sepsis repo's ``backend/ml/yaib/seqmodel.py``) must reproduce them from the saved weights."""
    was = model.training
    model.eval()
    with torch.no_grad():
        out = model.risk(*probe_input())
    model.train(was)
    return [[round(float(x), 6) for x in row] for row in out]


#: a standardized value is clipped here: a typo of 10,000 must not dominate a batch
CLIP = 10.0


@dataclass
class Scaler:
    """Per-variable centre and scale, fitted on observed values of one source's training stays."""

    centre: np.ndarray
    scale: np.ndarray
    static_centre: np.ndarray
    static_scale: np.ndarray
    source: str = ""
    stays: int = 0
    observed: list = field(default_factory=list)  # per dynamic variable: how many values the fit saw

    @staticmethod
    def _robust(column: np.ndarray) -> tuple[float, float]:
        x = column[np.isfinite(column)]
        if x.size == 0:
            return 0.0, 1.0
        centre = float(np.median(x))
        q1, q3 = np.percentile(x, [25, 75])
        scale = float(q3 - q1) / 1.349
        if not np.isfinite(scale) or scale <= 1e-6:
            sd = float(np.std(x))
            scale = sd if sd > 1e-6 else 1.0
        return centre, scale

    @classmethod
    def fit(cls, values: list, static: np.ndarray, source: str = "") -> Scaler:
        stacked = np.concatenate(values, axis=0) if values else np.empty((0, len(DYNAMIC)), np.float32)
        dyn = [cls._robust(stacked[:, j]) for j in range(len(DYNAMIC))]
        sta = [cls._robust(static[:, j]) for j in range(len(STATIC))]
        return cls(
            centre=np.array([c for c, _ in dyn], np.float32),
            scale=np.array([s for _, s in dyn], np.float32),
            static_centre=np.array([c for c, _ in sta], np.float32),
            static_scale=np.array([s for _, s in sta], np.float32),
            source=source,
            stays=len(values),
            observed=[int(np.isfinite(stacked[:, j]).sum()) for j in range(len(DYNAMIC))],
        )

    def dynamic(self, v: np.ndarray) -> np.ndarray:
        """Standardized and clipped; a missing value stays NaN."""
        return np.clip((v - self.centre) / self.scale, -CLIP, CLIP).astype(np.float32)

    def static(self, s: np.ndarray) -> np.ndarray:
        return np.clip((s - self.static_centre) / self.static_scale, -CLIP, CLIP).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "centre": self.centre.tolist(),
            "scale": self.scale.tolist(),
            "static_centre": self.static_centre.tolist(),
            "static_scale": self.static_scale.tolist(),
            "source": self.source,
            "stays": self.stays,
            "observed": list(self.observed),
            "schema": SCHEMA,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Scaler:
        if d.get("schema") != SCHEMA:
            raise ValueError(f"scaler for schema {d.get('schema')!r}, expected {SCHEMA!r}")
        return cls(
            centre=np.array(d["centre"], np.float32),
            scale=np.array(d["scale"], np.float32),
            static_centre=np.array(d["static_centre"], np.float32),
            static_scale=np.array(d["static_scale"], np.float32),
            source=d.get("source", ""),
            stays=int(d.get("stays", 0)),
            observed=list(d.get("observed", [])),
        )

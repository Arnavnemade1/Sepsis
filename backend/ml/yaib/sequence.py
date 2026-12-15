"""A causal sequence learner under YAIB's protocol: a member the tree blend can take in.

WHAT IT FITS
For each (repetition, fold) of YAIB's protocol (``splits.py``, the split ``bench.run`` uses), a causal encoder
(``seqmodel.py``: a GRU, a dilated TCN or a windowed transformer) with an hourly sepsis head is trained on the
run's training stays, with every labelled hour as a target. It stops early on the run's validation AUROC over
every labelled validation hour, and keeps its best epoch. It scores each validation and test stay whole, hour by
hour: the score at hour t has seen hours 0 to t only, as the trees' features have.

WHAT IT WRITES, as ``bench.run`` does
- each run's validation predictions, ``val_r{r}_f{f}.parquet`` (``--save-validation``), and test predictions,
  ``ours_r{r}_f{f}.parquet`` (``--predictions``): stay_id, hour, label and p over the labelled hours of those
  stays, in the cohort's (stay, hour) order. These are the rows the trees score, in their order, so
  ``yaib_ensemble`` can blend this model with them. The rows are checked against the trees' rule key by key,
  not by count;
- a ``yaib_bench/1`` result: per run the validation AUROC and the epochs trained (as ``rounds``), and test
  metrics unless ``--validation-only``.

INPUTS. Each run standardizes the 48 hourly variables and the 4 statics with its own training stays' statistics
(median, and interquartile range / 1.349), so no statistic crosses into its validation or test stays.

RESUMING. ``--resume-dir`` keeps each run's finished fit and, while a run trains, its state after every epoch. A
run stopped part way resumes from its last finished epoch and ends where an unbroken run would. Each epoch's
order and dropout come from (seed, run, epoch), not from a generator carried across epochs. A directory belongs
to one configuration, cohort and implementation; anything else is refused, as the trees' checkpoints are.

PRETRAINED ENCODERS. ``--pretrained`` starts from a checkpoint of Forge's pretraining lane. Its architecture must
be the plan's, every parameter must load by name and shape, and this copy of the encoders must reproduce the
logits the checkpoint recorded.

MEMORY. The cohort's variables are held once, as float32 (eICU's 6.4M hours: 1.2 GB), and each batch is
standardized as it is built. A run whose planned peak would not fit the host's free memory is refused up front.

    python -m backend.ml.yaib.sequence run <cohort> --seed 1234 --threads 2 --resume-dir /lake/yaib-work/x \\
        --runs 0:0,0:1 --validation-only --save-validation /lake/yaib-work/validation/x --out result.json

Outputs are aggregates; the predictions it writes stay in the lake.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from backend.ml.yaib import seqmodel as M
from backend.ml.yaib import splits as SP
from backend.ml.yaib.cohort import DYNAMIC, GROUP, STATIC, Cohort

SCHEMA_STORE = "yaib_sequence_store/1"
SCHEDULES = {
    "full": {"encoder_lr_scale": 1.0, "head_warmup_epochs": 0},
    # the head alone first, so its random start cannot wreck a pretrained encoder; then a slower encoder
    "gentle": {"encoder_lr_scale": 0.3, "head_warmup_epochs": 1},
}
PREDICT_BATCH = 256


@dataclass(frozen=True)
class SeqConfig:
    arch: str = "gru"
    hidden: int = 64
    layers: int = 1
    dropout: float = 0.1
    kernel: int = 3            # TCN
    heads: int = 4             # transformer
    context: int = 96          # transformer: hours each hour attends to
    lr: float = 1e-3
    weight_decay: float = 0.01
    batch: int = 64            # stays a step
    max_epochs: int = 30       # a cap: a run should stop early on validation AUROC first
    patience: int = 3          # epochs without a better validation AUROC before stopping
    schedule: str = "full"     # see SCHEDULES
    balanced: bool = True      # weight positive hours by negatives / positives among the training hours
    threads: int = 2
    seed: int = 0              # the model's seed (initialisation, order, dropout); the split's is the run's --seed

    def check(self) -> "SeqConfig":
        if self.arch not in M.ARCHS:
            raise ValueError(f"arch must be one of {M.ARCHS}, not {self.arch!r}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {sorted(SCHEDULES)}, not {self.schedule!r}")
        if self.arch == "transformer" and self.hidden % self.heads:
            raise ValueError(f"hidden {self.hidden} is not a multiple of heads {self.heads}")
        for name in ("hidden", "layers", "batch", "max_epochs", "patience", "threads", "kernel", "heads", "context"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not (0.0 <= self.dropout < 1.0 and self.lr > 0 and self.weight_decay >= 0):
            raise ValueError("dropout must be in [0, 1), lr positive and weight_decay non-negative")
        return self

    def architecture(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in M.ARCH_KEYS}


# --------------------------------------------------------------------------- #
# the cohort, packed once
# --------------------------------------------------------------------------- #
@dataclass
class Packed:
    """The cohort as the learner reads it. Rows keep the cohort's (stay, hour) order; a stay's rows are
    ``start[i]:start[i] + length[i]``."""
    values: np.ndarray      # float32 [rows, 48], raw units, NaN where unmeasured
    hours: np.ndarray       # float32 [rows]
    label: np.ndarray       # float64 [rows], NaN where YAIB has no label
    stay: np.ndarray        # [rows], the cohort's own stay ids (dtype kept, as the trees write them)
    ids: np.ndarray         # [stays], ascending
    start: np.ndarray       # int64 [stays]
    length: np.ndarray      # int64 [stays]
    static: np.ndarray      # float32 [stays, 4], raw units, NaN where missing

    def positions(self, stays: np.ndarray) -> np.ndarray:
        """Positions of these stay ids in ``ids``, ascending; every id must be a stay of the cohort."""
        stays = np.sort(np.asarray(stays))
        pos = np.searchsorted(self.ids, stays)
        if len(stays) and (pos.max() >= len(self.ids) or not np.array_equal(self.ids[pos], stays)):
            raise ValueError("a split names a stay the cohort does not have")
        return pos

    def rows(self, pos: np.ndarray) -> np.ndarray:
        """The rows of these stays (positions, ascending), in cohort order."""
        if len(pos) == 0:
            return np.empty(0, np.int64)
        lengths = self.length[pos]
        offsets = np.repeat(self.start[pos] - np.r_[0, np.cumsum(lengths)[:-1]], lengths)
        return np.arange(int(lengths.sum()), dtype=np.int64) + offsets


def pack(cohort: Cohort) -> Packed:
    """Move the cohort's variables into one float32 array, a column at a time, so no second full-size frame is
    ever held. The cohort keeps only its stay ids and hours afterwards."""
    dyn = cohort.dyn
    stay = dyn[GROUP].to_numpy().copy()
    if len(stay) and np.any(np.diff(stay) < 0):
        raise ValueError("the cohort's rows are not sorted by stay")
    values = np.empty((len(dyn), len(DYNAMIC)), np.float32)
    for j, name in enumerate(DYNAMIC):
        values[:, j] = dyn[name].to_numpy(np.float32)
        del dyn[name]
    hours = dyn["hour"].to_numpy(np.float32)
    cohort.dyn = dyn[[GROUP, "hour"]]
    start = np.flatnonzero(np.r_[True, stay[1:] != stay[:-1]]).astype(np.int64) if len(stay) else np.empty(0, np.int64)
    length = np.diff(np.r_[start, len(stay)]).astype(np.int64)
    ids = stay[start]
    sta = cohort.sta.set_index(GROUP)
    static = sta.reindex(ids)[STATIC].to_numpy(np.float32)
    label = np.asarray(cohort.label, np.float64)
    return Packed(values, hours, label, stay, ids, start, length, static)


def fit_scaler(P: Packed, train_pos: np.ndarray, source: str) -> M.Scaler:
    """``M.Scaler.fit``'s statistics over the training stays' rows, one column at a time (the same numbers,
    without stacking every training row at once)."""
    rows = P.rows(train_pos)
    dyn = [M.Scaler._robust(P.values[rows, j]) for j in range(len(DYNAMIC))]
    sta = [M.Scaler._robust(P.static[train_pos, j]) for j in range(len(STATIC))]
    return M.Scaler(
        centre=np.array([c for c, _ in dyn], np.float32),
        scale=np.array([s for _, s in dyn], np.float32),
        static_centre=np.array([c for c, _ in sta], np.float32),
        static_scale=np.array([s for _, s in sta], np.float32),
        source=source,
        stays=int(len(train_pos)),
        observed=[int(np.isfinite(P.values[rows, j]).sum()) for j in range(len(DYNAMIC))],
    )


def batch(P: Packed, scaler: M.Scaler, pos: Sequence[int]) -> Dict[str, torch.Tensor]:
    """These stays, whole, as padded tensors (padding after each stay), standardized by ``scaler``."""
    pos = np.asarray(pos)
    t_len = int(P.length[pos].max())
    b = len(pos)
    values = np.full((b, t_len, len(DYNAMIC)), np.nan, np.float32)
    labels = np.full((b, t_len), np.nan, np.float32)
    hours = np.zeros((b, t_len), np.float32)
    for k, i in enumerate(pos):
        s, n = int(P.start[i]), int(P.length[i])
        values[k, :n] = scaler.dynamic(P.values[s:s + n])
        labels[k, :n] = P.label[s:s + n]
        hours[k, :n] = P.hours[s:s + n]
    return {"values": torch.from_numpy(values), "static": torch.from_numpy(scaler.static(P.static[pos])),
            "labels": torch.from_numpy(labels), "hours": torch.from_numpy(hours)}


def buckets(lengths: np.ndarray, size: int, rng: Optional[np.random.Generator]) -> List[np.ndarray]:
    """Batches (indices into ``lengths``) of stays of similar length, so little of a batch is padding. With
    ``rng`` the stays and then the batches are shuffled; without, they keep their order within each span."""
    order = rng.permutation(len(lengths)) if rng is not None else np.arange(len(lengths))
    out = []
    span = size * 20
    for s in range(0, len(order), span):
        chunk = order[s:s + span]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        out.extend(chunk[i:i + size] for i in range(0, len(chunk), size))
    if rng is not None:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


def predict(model: M.SeqModel, P: Packed, scaler: M.Scaler, pos: np.ndarray) -> np.ndarray:
    """p(sepsis) at every row of these stays (positions, ascending), in cohort order."""
    model.eval()
    lengths = P.length[pos]
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    out = np.full(int(lengths.sum()), np.nan)
    with torch.no_grad():
        for idx in buckets(lengths, PREDICT_BATCH, None):
            b = batch(P, scaler, pos[idx])
            p = torch.sigmoid(model.risk(b["values"], b["static"], b["hours"]).double()).numpy()
            for k, j in enumerate(idx):
                out[offsets[j]:offsets[j] + lengths[j]] = p[k, :lengths[j]]
    if not np.isfinite(out).all():
        raise RuntimeError("a prediction is not finite")
    return out


# --------------------------------------------------------------------------- #
# the rows a member must score
# --------------------------------------------------------------------------- #
def labelled_rows(P: Packed, stays: np.ndarray) -> np.ndarray:
    """``bench.run``'s rule for a split's rows: every row of these stays whose label is finite, in cohort order."""
    return np.flatnonzero(np.isin(P.stay, stays) & np.isfinite(P.label))


def scored(P: Packed, pos: np.ndarray, p_rows: np.ndarray, stays: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The trees' rows for ``stays`` (``labelled_rows``) and this model's p on them. The labelled rows of the stays
    this model scored must be exactly those rows, in that order, or nothing is returned. (Across files,
    ``yaib_ensemble.aligned`` then compares every member's stay ids, hours and labels before it blends.)"""
    rows = P.rows(pos)
    keep = np.isfinite(P.label[rows])
    theirs = labelled_rows(P, stays)
    if not np.array_equal(rows[keep], theirs):
        raise ValueError("the rows this model scored are not the rows the trees score")
    return theirs, p_rows[keep]


# --------------------------------------------------------------------------- #
# models, pretrained encoders
# --------------------------------------------------------------------------- #
def sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pretrained(path: str, cfg: SeqConfig) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """The weights of a pretraining lane checkpoint, and what it is, if it is this plan's architecture and this
    copy of the encoders reproduces the logits it recorded."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    meta = blob.get("meta", {})
    if meta.get("schema") != M.SCHEMA:
        raise ValueError(f"checkpoint schema {meta.get('schema')!r}, expected {M.SCHEMA!r}")
    if meta.get("data_class") not in ("open", "credentialed"):
        raise ValueError("the checkpoint does not record the class of the data it was trained on")
    theirs = {k: meta["config"][k] for k in M.ARCH_KEYS}
    if theirs != cfg.architecture():
        raise ValueError(f"the checkpoint's architecture {theirs} is not the plan's {cfg.architecture()}")
    model = M.SeqModel(theirs)
    model.load_state_dict(blob["state"])  # strict: every name and shape
    recorded = meta.get("fingerprint")
    if recorded is None:
        raise ValueError("the checkpoint records no fingerprint, so this copy of the encoders cannot be checked")
    got = np.array(M.fingerprint(model))
    if got.shape != np.array(recorded).shape or not np.allclose(got, np.array(recorded), atol=1e-4, rtol=0):
        raise ValueError("this copy of the encoders does not reproduce the logits the checkpoint recorded")
    info = {"sha256": sha_file(path), "sources": meta.get("sources"), "data_class": meta["data_class"],
            "digest": meta.get("digest", ""), "fingerprint_max_diff": float(np.abs(got - np.array(recorded)).max())}
    return blob["state"], info


def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0])


def model_for(cfg: SeqConfig, rep: int, fold: int, pretrained: Optional[Dict[str, torch.Tensor]]) -> M.SeqModel:
    torch.manual_seed(_seed(cfg.seed, rep, fold, 1 << 20))
    model = M.SeqModel(cfg.architecture())
    if pretrained is not None:
        model.load_state_dict(pretrained)
    return model


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def _save(obj: Any, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit_run(P: Packed, sp: SP.Split, cfg: SeqConfig, source: str, pretrained=None,
            state_path: Optional[str] = None, log: Callable[[str], None] = print,
            stop_after_epochs: Optional[int] = None) -> Dict[str, Any]:
    """Train on ``sp.train``, stop early on ``sp.val``, score ``sp.val`` and ``sp.test`` whole. With
    ``state_path`` the state after each epoch is kept there and a run is resumed from it.
    ``stop_after_epochs`` stops after that many epochs in this call (to test resuming), returning None."""
    torch.set_num_threads(cfg.threads)
    t0 = time.time()
    train_pos, val_pos, test_pos = P.positions(sp.train), P.positions(sp.val), P.positions(sp.test)
    scaler = fit_scaler(P, train_pos, source)
    y_train = P.label[P.rows(train_pos)]
    pos_n, neg_n = float(np.sum(y_train == 1)), float(np.sum(y_train == 0))
    pos_weight = torch.tensor(neg_n / max(pos_n, 1.0) if cfg.balanced else 1.0)
    val_rows = P.rows(val_pos)
    val_keep = np.isfinite(P.label[val_rows])
    y_val = P.label[val_rows][val_keep]

    model = model_for(cfg, sp.repetition, sp.fold, pretrained)
    plan = SCHEDULES[cfg.schedule]
    head, encoder = model.head_parameters(), model.encoder_parameters()
    opt = torch.optim.AdamW([{"params": head, "lr": cfg.lr},
                             {"params": encoder, "lr": cfg.lr * plan["encoder_lr_scale"]}],
                            weight_decay=cfg.weight_decay)
    state = {"epoch": 0, "best": -1.0, "best_epoch": -1, "stale": 0, "history": [], "best_state": None,
             "seconds": 0.0}
    if state_path and os.path.exists(state_path):
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        if saved["split"] != sp.fingerprint():
            raise ValueError("the saved state belongs to another split")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        state = saved["state"]
        log(f"r{sp.repetition}f{sp.fold}: resuming after epoch {state['epoch'] - 1}")
    warm = plan["head_warmup_epochs"]
    lengths = P.length[train_pos]
    done_here = 0
    stopped = "cap"
    while state["epoch"] < cfg.max_epochs:
        epoch = state["epoch"]
        if state["stale"] >= cfg.patience and epoch > warm:
            stopped = "early"
            break
        e0 = time.time()
        for p in encoder:
            p.requires_grad_(epoch >= warm)
        model.train()
        torch.manual_seed(_seed(cfg.seed, sp.repetition, sp.fold, epoch))
        rng = np.random.default_rng(_seed(cfg.seed, sp.repetition, sp.fold, epoch, 1))
        total, seen = 0.0, 0
        for idx in buckets(lengths, cfg.batch, rng):
            b = batch(P, scaler, train_pos[idx])
            logit = model.risk(b["values"], b["static"], b["hours"])
            keep = torch.isfinite(b["labels"])
            if not bool(keep.any()):
                continue
            loss = F.binary_cross_entropy_with_logits(logit[keep], b["labels"][keep], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * int(keep.sum())
            seen += int(keep.sum())
        score = float(roc_auc_score(y_val, predict(model, P, scaler, val_pos)[val_keep]))
        state["history"].append({"epoch": epoch, "train_loss": round(total / max(seen, 1), 5),
                                 "val_auroc": round(score, 6), "encoder_trained": epoch >= warm,
                                 "seconds": round(time.time() - e0, 1)})
        log(f"r{sp.repetition}f{sp.fold} epoch {epoch}: loss {total / max(seen, 1):.4f} val AUROC {score:.4f}")
        if score > state["best"] + 1e-6:
            state.update(best=score, best_epoch=epoch, stale=0,
                         best_state={k: v.detach().clone() for k, v in model.state_dict().items()})
        else:
            state["stale"] += 1
        state["epoch"] = epoch + 1
        state["seconds"] += time.time() - e0
        if state_path:
            _save({"split": sp.fingerprint(), "model": model.state_dict(), "optimizer": opt.state_dict(),
                   "state": state}, state_path)
        done_here += 1
        if stop_after_epochs is not None and done_here >= stop_after_epochs:
            return None
    if state["stale"] >= cfg.patience and state["epoch"] > warm:
        stopped = "early"
    for p in encoder:
        p.requires_grad_(True)
    model.load_state_dict(state["best_state"])
    pv_rows = predict(model, P, scaler, val_pos)
    p_rows = predict(model, P, scaler, test_pos)
    va, pv = scored(P, val_pos, pv_rows, sp.val)
    te, p = scored(P, test_pos, p_rows, sp.test)
    return {"p": p, "pv": pv, "va": va, "te": te, "val_auroc": float(state["best"]),
            "epochs": int(state["epoch"]), "best_epoch": int(state["best_epoch"]), "stopped": stopped,
            "history": state["history"], "seconds": round(state["seconds"] + (time.time() - t0), 1),
            "pos_weight": round(float(pos_weight), 4), "train_stays": int(len(train_pos))}


# --------------------------------------------------------------------------- #
# the store: one configuration's fits
# --------------------------------------------------------------------------- #
class Store:
    """A resume directory: its experiment (cohort, configuration, protocol, code, environment), each run's state
    while it trains, and each run's finished fit. Any other experiment is refused."""

    def __init__(self, root: str, spec: Dict[str, Any]):
        self.root = Path(root)
        self.spec = spec
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    @contextlib.contextmanager
    def locked(self) -> Iterator["Store"]:
        with (self.root / "checkpoint.lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("This checkpoint is already in use") from None
            try:
                path = self.root / "experiment.json"
                if path.exists():
                    if json.loads(path.read_text()) != self.spec:
                        raise ValueError("Experiment changed; choose a new checkpoint directory")
                else:
                    if any(p.name != "checkpoint.lock" for p in self.root.iterdir()):
                        raise ValueError("Checkpoint directory contains unowned artifacts")
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(self.spec, indent=1, sort_keys=True))
                    os.replace(tmp, path)
                yield self
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def state_path(self, rep: int, fold: int) -> str:
        return str(self.root / f"state_r{rep}_f{fold}.pt")

    def _fit(self, rep: int, fold: int) -> Path:
        return self.root / f"fit_r{rep}_f{fold}.pt"

    def load_fit(self, rep: int, fold: int, split: str, n_val: int, n_test: int) -> Optional[Dict[str, Any]]:
        path = self._fit(rep, fold)
        if not path.exists():
            return None
        fit = torch.load(path, map_location="cpu", weights_only=False)
        if fit["split"] != split or len(fit["pv"]) != n_val or len(fit["p"]) != n_test:
            raise ValueError(f"the saved fit of run {rep}:{fold} does not match its split")
        return fit

    def save_fit(self, rep: int, fold: int, split: str, fit: Dict[str, Any]) -> None:
        _save({**{k: v for k, v in fit.items() if k not in ("va", "te")}, "split": split}, str(self._fit(rep, fold)))
        with contextlib.suppress(FileNotFoundError):
            os.remove(self.state_path(rep, fold))


def experiment(cohort: Cohort, cfg: SeqConfig, protocol: Dict[str, Any], pretrained: Optional[Dict[str, Any]]):
    from backend.ml.yaib.checkpoint import experiment_spec

    spec = experiment_spec(cohort, asdict(cfg), protocol, "sequence")
    spec["learner"] = "sequence"
    spec["environment"]["packages"]["torch"] = torch.__version__
    spec["pretrained"] = None if pretrained is None else pretrained["sha256"]
    return spec


# --------------------------------------------------------------------------- #
# memory
# --------------------------------------------------------------------------- #
def memory_plan(rows: int, stays: int, cfg: SeqConfig, max_hours: int = 169) -> Dict[str, Any]:
    """The learner's own peak after the cohort is packed: the variables once, the run's row indices and scores,
    and a batch's activations, plus the interpreter and torch. Compared with what the host has free."""
    from backend.ml.yaib import features as FE

    packed = rows * (len(DYNAMIC) * 4 + 4 + 8 + 8 + 8)          # values, hours, label, stay, (+ hour frame)
    per_run = rows * (8 + 8 + 1) * 2                              # row indices, scores, masks (train and val)
    width = M.N_FEATURES + cfg.hidden * (6 * cfg.layers + 4)
    acts = max(cfg.batch, PREDICT_BATCH) * max_hours * width * 4 * 3
    need = packed + per_run + acts + 600 * 2 ** 20
    # MemAvailable where the host reports it (Linux, as on the worker); a Mac's free-page count is not comparable
    free = FE._mem_available() if os.path.exists("/proc/meminfo") else None
    cap = FE._cgroup_limit()
    limit = min(x for x in (free, cap) if x is not None) if (free or cap) else None
    return {"need_gb": round(need / 1e9, 2), "available_gb": None if limit is None else round(limit / 1e9, 2),
            "fits": None if limit is None else need < 0.85 * limit}


# --------------------------------------------------------------------------- #
# the protocol
# --------------------------------------------------------------------------- #
def _write(path: str, stay, hour, y, p) -> None:
    tmp = path + ".tmp"
    pd.DataFrame({"stay_id": stay, "hour": hour, "label": y, "p": p}).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def run(cohort: Cohort, cfg: SeqConfig = SeqConfig(), cv_repetitions: int = 5, cv_folds: int = 5,
        seed: int = SP.YAIB_CLI_SEED, runs: Optional[Sequence[tuple]] = None,
        predictions_dir: Optional[str] = None, resume_dir: Optional[str] = None,
        validation_only: bool = False, validation_dir: Optional[str] = None,
        pretrained: Optional[str] = None, memory_check: bool = True,
        log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Every (repetition, fold) of YAIB's protocol, as ``bench.run`` runs it for the trees. ``runs`` limits it to
    some pairs. The cohort's variables are moved out of ``cohort`` (it keeps its ids and hours)."""
    from backend.ml.yaib.bench import _metric, yaib_summary

    cfg = cfg.check()
    weights, info = (load_pretrained(pretrained, cfg) if pretrained else (None, None))
    protocol = {"cv_repetitions": cv_repetitions, "cv_folds": cv_folds, "seed": seed}
    store = Store(resume_dir, experiment(cohort, cfg, protocol, info)) if resume_dir else None
    with (store.locked() if store else contextlib.nullcontext(None)) as ckpt:
        t0 = time.time()
        P = pack(cohort)
        if memory_check:
            plan = memory_plan(len(P.stay), len(P.ids), cfg)
            if plan["fits"] is False:
                raise MemoryError(f"planned peak {plan['need_gb']:.1f} GB, free {plan['available_gb']:.1f} GB; "
                                  "memory safety margin exceeded")
        labels = cohort.stay_labels()
        y_all = np.nan_to_num(P.label, nan=0.0)
        hour = cohort.dyn["hour"].to_numpy()   # the cohort's own hours, written as the trees write them
        per_run: List[Dict[str, Any]] = []
        for sp in SP.all_splits(labels, cv_repetitions, cv_folds, seed):
            if runs is not None and (sp.repetition, sp.fold) not in runs:
                continue
            va, te = labelled_rows(P, sp.val), labelled_rows(P, sp.test)
            fit = ckpt.load_fit(sp.repetition, sp.fold, sp.fingerprint(), len(va), len(te)) if ckpt else None
            if fit is None:
                fit = fit_run(P, sp, cfg, cohort.name, weights,
                              ckpt.state_path(sp.repetition, sp.fold) if ckpt else None, log)
                if ckpt:
                    ckpt.save_fit(sp.repetition, sp.fold, sp.fingerprint(), fit)
            if validation_dir:
                os.makedirs(validation_dir, mode=0o700, exist_ok=True)
                _write(os.path.join(validation_dir, f"val_r{sp.repetition}_f{sp.fold}.parquet"),
                       P.stay[va], hour[va], y_all[va], fit["pv"])
            m = {} if validation_only else _metric(y_all[te], fit["p"])
            per_run.append({"repetition": sp.repetition, "fold": sp.fold, "split": sp.fingerprint(),
                            "rounds": fit["epochs"], "best_epoch": fit["best_epoch"], "stopped": fit["stopped"],
                            "val_auroc": fit["val_auroc"], "test_rows": int(len(te)),
                            "test_stays": int(len(sp.test)), "train_stays": fit["train_stays"],
                            "seconds": fit["seconds"], **m})
            if predictions_dir:
                os.makedirs(predictions_dir, exist_ok=True)
                _write(os.path.join(predictions_dir, f"ours_r{sp.repetition}_f{sp.fold}.parquet"),
                       P.stay[te], hour[te], y_all[te], fit["p"])
        va_au = np.array([r["val_auroc"] for r in per_run], float)
        tested = {}
        if not validation_only:
            au = np.array([r["auroc"] for r in per_run], float)
            pr = np.array([r["auprc"] for r in per_run], float)
            tested = {"yaib_metric": {**yaib_summary("auroc", au), **yaib_summary("auprc", pr),
                                      "n_runs": int(np.isfinite(au).sum())}}
        n_params = sum(p.numel() for p in M.SeqModel(cfg.architecture()).parameters())
        return {
            "schema": "yaib_bench/1",
            "cohort": {"name": cohort.name, "stays": int(len(labels)), "septic_stays": int(labels.sum()),
                       "rows": int(len(P.stay)), "labelled_rows": int(np.isfinite(P.label).sum())},
            "protocol": {**protocol,
                         "split_source": "YAIB make_single_split_polars, reproduced (backend/ml/yaib/splits.py)"},
            "model": {"learner": "sequence", **asdict(cfg), "parameters": int(n_params),
                      "inputs": "48 hourly variables carried forward, measured-now flags, hours since measured; "
                                "4 statics with missing flags; log(1 + hour); standardized per run",
                      "pretrained": info},
            "validation_only": validation_only,
            "runs": per_run,
            **tested,
            "validation_metric": yaib_summary("val_auroc", va_au),
            "seconds": round(time.time() - t0, 1),
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from backend.ml.yaib.cohort import load

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="YAIB's runs on a cohort directory, with a causal sequence model")
    r.add_argument("cohort")
    r.add_argument("--seed", type=int, default=SP.YAIB_CLI_SEED, help="the seed the YAIB baselines ran with")
    r.add_argument("--repetitions", type=int, default=5)
    r.add_argument("--folds", type=int, default=5)
    r.add_argument("--runs", help="only these runs, e.g. 0:0,0:1 (development; select on validation AUROC)")
    r.add_argument("--validation-only", action="store_true", help="leave every test metric out of the result")
    r.add_argument("--resume-dir", help="keep each run's fit and per-epoch state here (inside the lake)")
    r.add_argument("--predictions", help="write each run's test predictions here (rows: inside the lake)")
    r.add_argument("--save-validation", help="write each run's validation predictions here (rows: inside the lake)")
    r.add_argument("--pretrained", help="start from this pretraining lane checkpoint")
    r.add_argument("--out", required=True)
    d = SeqConfig()
    r.add_argument("--arch", default=d.arch, choices=M.ARCHS)
    for name in ("hidden", "layers", "kernel", "heads", "context", "batch", "max_epochs", "patience", "threads"):
        r.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(d, name))
    for name in ("dropout", "lr", "weight_decay"):
        r.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(d, name))
    r.add_argument("--schedule", default=d.schedule, choices=sorted(SCHEDULES))
    r.add_argument("--unbalanced", action="store_true", help="do not weight positive hours up")
    r.add_argument("--model-seed", type=int, default=d.seed)
    a = ap.parse_args(argv)
    cfg = SeqConfig(arch=a.arch, hidden=a.hidden, layers=a.layers, dropout=a.dropout, kernel=a.kernel,
                    heads=a.heads, context=a.context, lr=a.lr, weight_decay=a.weight_decay, batch=a.batch,
                    max_epochs=a.max_epochs, patience=a.patience, schedule=a.schedule, balanced=not a.unbalanced,
                    threads=a.threads, seed=a.model_seed)
    runs = None if not a.runs else [tuple(int(x) for x in s.split(":")) for s in a.runs.split(",")]
    os.umask(0o077)
    res = run(load(a.cohort), cfg, a.repetitions, a.folds, a.seed, runs=runs, predictions_dir=a.predictions,
              resume_dir=a.resume_dir, validation_only=a.validation_only, validation_dir=a.save_validation,
              pretrained=a.pretrained)
    tmp = a.out + ".tmp"
    Path(tmp).write_text(json.dumps(res, indent=1, sort_keys=True))
    os.replace(tmp, a.out)
    v = res["validation_metric"]
    print(f"validation AUROC {v.get('val_auroc_mean', math.nan):.4f} over {len(res['runs'])} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

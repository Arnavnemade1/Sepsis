"""Run a YAIB deep-learning baseline (the GRU) and keep its per-hour test predictions.

YAIB af9a5b3 writes ``pred_indicators.csv`` only for its ML models (``MLWrapper.test_step``
when ``BaseModule.debug`` is set). ``DLPredictionWrapper`` scores the test split in
``step_fn`` and keeps only the metrics, so a paired comparison with a YAIB neural baseline
needs the predictions saved some other way. This driver changes nothing YAIB trains or
scores. It:

1. records the test dataset YAIB builds (a subclass of the dataset class that only keeps a
   reference to the instance made for the test split);
2. during YAIB's own ``trainer.test``, repeats each test batch's forward pass on the same
   model, mask and ``output_transform`` that ``step_fn`` uses, and keeps the probabilities;
3. after the test epoch, also scores the stays YAIB's test loader leaves out. That loader has
   ``drop_last=True``, so up to one batch of test stays (batch size x 4) gets no score from
   YAIB. They are scored with the same tested model, so the file covers every labelled test
   hour, as the ML baselines' files do;
4. writes ``pred_indicators.csv`` (stay id, hour, label, p0, p1; rows in stay, hour order)
   and ``dl_predictions.json`` beside YAIB's own ``test_metrics.json``.

It checks itself on every run and fails the run if a check fails: each recorded label must
equal the dataset's label at that position, and the row counts must agree.
``deploy/physionet/yaib_gru_check.sh`` then requires the AUROC recomputed from the rows YAIB
scored to equal YAIB's logged test AUC.

Run it like ``backend.ml.yaib.run_baseline`` (YAIB's checkout as working directory)::

    python -m backend.ml.scripts.yaib_dl_baseline train -d <cohort> -n <name> \\
        -t BinaryClassification -tn Sepsis -m GRU_published --seed 1234 -l <logs> \\
        -hp train_common.ram_cache=False

``train_common.ram_cache=False`` (YAIB's own binding) builds each stay's padded item when it
is asked for instead of caching them all; full eICU does not fit the 7.6 GB worker with the
cache. On the eICU demo the two settings logged the same test metrics in all 5 folds.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

_STATE: dict = {"test_dataset": None, "recording": False, "batches": []}


def _probabilities(transformed) -> np.ndarray:
    """p(class 1) from YAIB's ``output_transform`` output, as a 1-d float array."""
    p = transformed[0]
    p = p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p)
    return p[:, -1] if p.ndim == 2 else p.reshape(-1)


def _hours(column) -> np.ndarray:
    """The SEQUENCE column as YAIB holds it, as floats (a duration becomes hours)."""
    import polars as pl

    if column.dtype == pl.Duration or isinstance(column.dtype, pl.Duration):
        return column.dt.total_seconds().to_numpy().astype(np.float64) / 3600.0
    return column.to_numpy().astype(np.float64)


def stay_rows(ds) -> List[tuple]:
    """Per stay, in item order: (stay id, labels, hours, valid positions) as ``_build_item`` sees them."""
    import polars as pl

    group, seq = ds.vars["GROUP"], ds.vars["SEQUENCE"]
    if seq not in ds.outcome_df.columns:
        raise ValueError(f"the outcome frame has no {seq} column, so hours cannot be written")
    hours = {part[group][0]: _hours(part[seq]) for part in ds.outcome_df.partition_by(group, maintain_order=True)}
    out = []
    for stay in ds._stay_order:
        labels = ds._label_arrays[stay]
        window = ds._feat_arrays[stay].shape[0]
        if len(labels) != window or len(hours[stay]) != window:
            raise ValueError(f"stay {stay}: {len(labels)} labels, {len(hours[stay])} hours, {window} feature rows")
        valid = np.flatnonzero(~np.isnan(labels))
        out.append((stay, labels, hours[stay], valid))
    return out


def _score_items(model, ds, indices: Sequence[int], batch_size: int) -> np.ndarray:
    """p(class 1) for the valid hours of the given stays, by step_fn's own forward, mask and transform."""
    import torch

    probs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            items = [ds[i] for i in indices[start:start + batch_size]]
            data = torch.stack([it[0] for it in items]).float().to(model.device)
            labels = torch.stack([it[1] for it in items]).to(model.device)
            mask = torch.stack([it[2] for it in items]).to(model.device)
            out = model(data)
            if isinstance(out, tuple) and len(out) == 2:
                out = out[0]
            prediction = torch.masked_select(out, mask.unsqueeze(-1)).reshape(-1, out.shape[-1])
            target = torch.masked_select(labels, mask)
            if target.numel():
                probs.append(_probabilities(model.output_transform((prediction, target))))
    return np.concatenate(probs) if probs else np.empty(0)


def write_predictions(model, ds, batches: list, save_dir: Path) -> dict:
    """Join the recorded batches to (stay, hour), score the stays YAIB dropped, write the file."""
    rows = stay_rows(ds)
    stays_seen = sum(b["stays"] for b in batches)
    rec_p = np.concatenate([b["p"] for b in batches]) if batches else np.empty(0)
    rec_y = np.concatenate([b["y"] for b in batches]) if batches else np.empty(0)
    exp_y = np.concatenate([r[1][r[3]] for r in rows[:stays_seen]]) if stays_seen else np.empty(0)
    if len(rec_y) != len(exp_y):
        raise ValueError(f"recorded {len(rec_y)} test hours, the dataset has {len(exp_y)} for those stays")
    if not np.array_equal(rec_y.astype(np.float32), exp_y.astype(np.float32)):
        raise ValueError("recorded labels differ from the dataset's: the test loader is not in item order")
    rest = list(range(stays_seen, len(rows)))
    batch = max((b["stays"] for b in batches), default=64)
    rest_p = _score_items(model, ds, rest, batch)
    exp_rest = sum(len(r[3]) for r in rows[stays_seen:])
    if len(rest_p) != exp_rest:
        raise ValueError(f"scored {len(rest_p)} hours of the dropped stays, expected {exp_rest}")

    ids = np.concatenate([np.full(len(r[3]), r[0], dtype=np.float64) for r in rows])
    hrs = np.concatenate([r[2][r[3]] for r in rows])
    ys = np.concatenate([r[1][r[3]] for r in rows]).astype(np.float64)
    p1 = np.concatenate([rec_p, rest_p]).astype(np.float64)
    table = np.column_stack([ids, hrs, ys, 1.0 - p1, p1])
    order = np.lexsort((table[:, 1], table[:, 0]))          # (stay, hour) order, as bench._join expects
    np.savetxt(save_dir / "pred_indicators.csv", table[order], delimiter=",")

    from sklearn.metrics import roc_auc_score

    scored_by_yaib = len(rec_p)
    info = {
        "stays": len(rows), "stays_scored_by_yaib": stays_seen, "stays_scored_here": len(rest),
        "hours": int(len(p1)), "hours_scored_by_yaib": int(scored_by_yaib),
        "auroc_yaib_rows": float(roc_auc_score(rec_y, rec_p)) if scored_by_yaib else None,
        "auroc_all_rows": float(roc_auc_score(ys, p1)),
    }
    (save_dir / "dl_predictions.json").write_text(json.dumps(info, indent=1))
    logging.info(f"saved {len(p1)} test-hour predictions ({len(rest)} dropped stays scored here): {info}")
    return info


def install() -> None:
    import icu_benchmarks.models.train as train
    from icu_benchmarks.data.constants import DataSplit
    from icu_benchmarks.models.wrappers import DLPredictionWrapper

    base = train.PredictionPolarsDataset

    class RecordedDataset(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.split == DataSplit.test or str(self.split) == "test":
                _STATE["test_dataset"] = self

    stock_test_step = DLPredictionWrapper.test_step
    stock_on_test_epoch_end = getattr(DLPredictionWrapper, "on_test_epoch_end", None)

    def test_step(self, batch, batch_idx, *args, **kwargs):
        import torch

        data, labels, mask = batch[0], batch[1].to(self.device), batch[2].to(self.device)
        with torch.no_grad():
            out = self(data.float().to(self.device))
            if isinstance(out, tuple) and len(out) == 2:
                out = out[0]
            prediction = torch.masked_select(out, mask.unsqueeze(-1)).reshape(-1, out.shape[-1])
            target = torch.masked_select(labels, mask)
            p = _probabilities(self.output_transform((prediction, target))) if target.numel() else np.empty(0)
        _STATE["batches"].append({"stays": int(data.shape[0]), "p": p, "y": target.detach().cpu().numpy()})
        return stock_test_step(self, batch, batch_idx, *args, **kwargs)

    def on_test_epoch_end(self, *args, **kwargs):
        result = stock_on_test_epoch_end(self, *args, **kwargs) if stock_on_test_epoch_end else None
        ds = _STATE["test_dataset"]
        if ds is None:
            raise RuntimeError("no test dataset was recorded")
        write_predictions(self, ds, _STATE["batches"], Path(self.logger.save_dir))
        _STATE["batches"] = []
        return result

    train.PredictionPolarsDataset = RecordedDataset
    DLPredictionWrapper.test_step = test_step
    DLPredictionWrapper.on_test_epoch_end = on_test_epoch_end
    logging.info("DL prediction recorder installed (YAIB's training and scoring unchanged)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    from icu_benchmarks.run import main as yaib_main

    install()
    yaib_main(tuple(sys.argv[1:] if argv is None else argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

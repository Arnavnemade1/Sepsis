"""Synthetic checks for the sequence learner (``backend/ml/yaib/sequence.py``); no credentialed data.

    rows        it scores the trees' rows, key by key, and yaib_ensemble blends it with a tree member
    causal      a score at hour t is unchanged by anything after t
    inputs      each run's statistics come from its training stays only
    learning    it learns the synthetic cohort's signal, and stops early on validation AUROC
    resume      a run stopped part way and resumed ends exactly where an unbroken run does
    store       a checkpoint directory belongs to one experiment; resumed fits are reused, not refitted
    pretrained  a pretraining lane checkpoint loads only if this copy reproduces its recorded logits
    plans       yaib_sweep and yaib_final run a sequence configuration through the same paths as a tree

python -m backend.ml.scripts.verify_yaib_sequence
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from backend.ml.scripts import yaib_ensemble as E
from backend.ml.scripts import yaib_final as FIN
from backend.ml.scripts import yaib_sweep as S
from backend.ml.scripts.verify_yaib import synthetic, write
from backend.ml.yaib import bench as B
from backend.ml.yaib import cohort as C
from backend.ml.yaib import seqmodel as M
from backend.ml.yaib import sequence as Q
from backend.ml.yaib import splits as SP

PAIRS = [(0, 0), (0, 1)]
TINY = Q.SeqConfig(hidden=16, max_epochs=4, patience=2, batch=16, threads=1)
TREE = B.TrainConfig(max_rounds=30, early_stopping=10, feature_fraction=0.3, bagging_fraction=0.7,
                     min_child_samples=20, num_leaves=7, learning_rate=0.1, threads=1)


def _dir(n=160, seed=7):
    return write(tempfile.mkdtemp(), *synthetic(n=n, seed=seed))


def _quiet(_):
    pass


class RowChecks(unittest.TestCase):
    def test_validation_and_test_rows_are_the_trees_rows_and_blend_with_a_tree(self):
        d, root = _dir(), tempfile.mkdtemp()
        B.run(C.load(d), TREE, runs=PAIRS, validation_only=True, memory_check=False,
              validation_dir=f"{root}/tree", predictions_dir=f"{root}/tree_test")
        res = Q.run(C.load(d), TINY, runs=PAIRS, validation_only=True, memory_check=False,
                    validation_dir=f"{root}/seq", predictions_dir=f"{root}/seq_test", log=_quiet)
        self.assertEqual(res["model"]["learner"], "sequence")
        self.assertTrue(all("auroc" not in r for r in res["runs"]) and "yaib_metric" not in res)
        for rep, fold in PAIRS:
            for kind, stem in (("", "val"), ("_test", "ours")):
                tree = pd.read_parquet(f"{root}/tree{kind}/{stem}_r{rep}_f{fold}.parquet")
                seq = pd.read_parquet(f"{root}/seq{kind}/{stem}_r{rep}_f{fold}.parquet")
                for col in ("stay_id", "hour", "label"):
                    np.testing.assert_array_equal(seq[col].to_numpy(), tree[col].to_numpy())
                    self.assertEqual(seq[col].dtype, tree[col].dtype)
                self.assertTrue(((seq.p > 0) & (seq.p < 1)).all())
            rows, L = E.aligned({"tree": pd.read_parquet(f"{root}/tree/val_r{rep}_f{fold}.parquet"),
                                 "seq": pd.read_parquet(f"{root}/seq/val_r{rep}_f{fold}.parquet")})
            self.assertEqual(L.shape[1], 2)
        sel = E.select({"tree": f"{root}/tree", "seq": f"{root}/seq"}, ["0:0", "0:1"], 3, 8)
        self.assertAlmostEqual(sum(sel["weights"].values()), 1.0)

    def test_rows_that_are_not_the_trees_rows_are_refused(self):
        P = Q.pack(C.load(_dir(n=40)))
        sp = SP.split(pd.Series(np.nan_to_num(P.label), index=P.stay).groupby(level=0).max(), 0, 0)
        pos = P.positions(sp.val)
        p = np.full(len(P.rows(pos)), 0.5)
        Q.scored(P, pos, p, sp.val)
        with self.assertRaises(ValueError):
            Q.scored(P, pos[1:], p[P.length[pos[0]]:], sp.val)   # a stay left out

    def test_unlabelled_hours_are_scored_but_not_written(self):
        dyn, sta, outc = synthetic(n=60, seed=3)
        outc = outc.drop(index=outc.index[::7])                    # YAIB has no label for these hours
        c = C.load(write(tempfile.mkdtemp(), dyn, sta, outc))
        self.assertTrue(np.isnan(c.label).any())
        root = tempfile.mkdtemp()
        Q.run(c, TINY, runs=[(0, 0)], validation_only=True, memory_check=False, validation_dir=root, log=_quiet)
        v = pd.read_parquet(f"{root}/val_r0_f0.parquet")
        self.assertTrue(np.isfinite(v.label).all() and len(v) > 0)


class CausalChecks(unittest.TestCase):
    def test_a_score_at_hour_t_ignores_everything_after_t(self):
        P = Q.pack(C.load(_dir(n=40)))
        pos = np.arange(len(P.ids))
        scaler = Q.fit_scaler(P, pos, "x")
        for arch in M.ARCHS:
            torch.manual_seed(0)
            model = M.SeqModel(replace(TINY, arch=arch, heads=4, context=12).architecture())
            before = Q.predict(model, P, scaler, pos)
            i = int(np.argmax(P.length))
            s, n = int(P.start[i]), int(P.length[i])
            cut = n // 2
            saved = P.values[s + cut:s + n].copy()
            P.values[s + cut:s + n] = 50.0                           # every later hour changed, and measured
            after = Q.predict(model, P, scaler, pos)
            P.values[s + cut:s + n] = saved
            off = int(P.length[:i].sum())
            # the TCN's convolution may be computed in tiles (Winograd) whose transforms mix nearby inputs with
            # coefficients that cancel only in exact arithmetic: rounding (about 1e-8), not information
            np.testing.assert_allclose(after[off:off + cut], before[off:off + cut], rtol=0, atol=1e-6, err_msg=arch)
            self.assertGreater(np.abs(after[off + cut:off + n] - before[off + cut:off + n]).max(), 1e-3, arch)
            np.testing.assert_array_equal(np.delete(after, np.arange(off, off + n)),
                                          np.delete(before, np.arange(off, off + n)))   # other stays: untouched


class InputChecks(unittest.TestCase):
    def test_statistics_come_from_training_stays_only(self):
        c = C.load(_dir(n=80))
        labels = c.stay_labels()
        P = Q.pack(c)
        sp = SP.split(labels, 0, 0)
        a = Q.fit_scaler(P, P.positions(sp.train), "x")
        for rows in (P.rows(P.positions(sp.val)), P.rows(P.positions(sp.test))):
            P.values[rows] = 1e6
        b = Q.fit_scaler(P, P.positions(sp.train), "x")
        np.testing.assert_array_equal(a.centre, b.centre)
        np.testing.assert_array_equal(a.scale, b.scale)
        # the same numbers as the lane's Scaler.fit on the same stays
        P2 = Q.pack(C.load(_dir(n=80)))
        pos = P2.positions(sp.train)
        ref = M.Scaler.fit([P2.values[P2.start[i]:P2.start[i] + P2.length[i]] for i in pos], P2.static[pos], "x")
        mine = Q.fit_scaler(P2, pos, "x")
        np.testing.assert_allclose(mine.centre, ref.centre)
        np.testing.assert_allclose(mine.scale, ref.scale)
        np.testing.assert_allclose(mine.static_scale, ref.static_scale)

    def test_the_cohort_is_packed_once_and_left_with_its_ids_and_hours(self):
        c = C.load(_dir(n=30))
        dyn = c.dyn.copy()
        P = Q.pack(c)
        self.assertEqual(list(c.dyn.columns), ["stay_id", "hour"])
        self.assertEqual(P.values.dtype, np.float32)
        np.testing.assert_array_equal(P.values, dyn[C.DYNAMIC].to_numpy(np.float32))
        np.testing.assert_array_equal(P.rows(np.arange(len(P.ids))), np.arange(len(dyn)))


class LearningChecks(unittest.TestCase):
    def test_it_learns_the_signal_and_stops_early(self):
        c = C.load(_dir(n=240, seed=11))
        res = Q.run(c, replace(TINY, max_epochs=25, patience=3, hidden=24), runs=PAIRS, validation_only=True,
                    memory_check=False, log=_quiet)
        for r in res["runs"]:
            self.assertGreater(r["val_auroc"], 0.8)
            self.assertEqual(r["stopped"], "early")
            self.assertLess(r["best_epoch"], r["rounds"])


class ResumeChecks(unittest.TestCase):
    def test_a_run_stopped_part_way_ends_where_an_unbroken_run_does(self):
        c = C.load(_dir(n=120))
        labels = c.stay_labels()
        P = Q.pack(c)
        sp = SP.split(labels, 0, 1)
        cfg = replace(TINY, max_epochs=5, patience=9)
        whole = Q.fit_run(P, sp, cfg, "x", log=_quiet)
        state = os.path.join(tempfile.mkdtemp(), "state.pt")
        self.assertIsNone(Q.fit_run(P, sp, cfg, "x", state_path=state, log=_quiet, stop_after_epochs=2))
        resumed = Q.fit_run(P, sp, cfg, "x", state_path=state, log=_quiet)
        np.testing.assert_array_equal(resumed["pv"], whole["pv"])
        np.testing.assert_array_equal(resumed["p"], whole["p"])
        strip = lambda h: [{k: v for k, v in e.items() if k != "seconds"} for e in h]  # noqa: E731
        self.assertEqual(strip(resumed["history"]), strip(whole["history"]))

    def test_the_gentle_schedule_trains_the_head_alone_first(self):
        P = Q.pack(C.load(_dir(n=60)))
        sp = SP.split(pd.Series(np.nan_to_num(P.label), index=P.stay).groupby(level=0).max(), 0, 0)
        fit = Q.fit_run(P, sp, replace(TINY, schedule="gentle", max_epochs=2, patience=9), "x", log=_quiet)
        self.assertEqual([h["encoder_trained"] for h in fit["history"]], [False, True])


class StoreChecks(unittest.TestCase):
    def test_fits_are_reused_and_another_experiment_is_refused(self):
        d, work = _dir(n=80), tempfile.mkdtemp()
        out = f"{work}/seq"
        a = Q.run(C.load(d), TINY, runs=[(0, 0)], validation_only=True, memory_check=False, resume_dir=out,
                  log=_quiet)
        with patch.object(Q, "fit_run", side_effect=AssertionError("refitted")):
            b = Q.run(C.load(d), TINY, runs=[(0, 0)], validation_only=True, memory_check=False, resume_dir=out,
                      log=_quiet)
        self.assertEqual(a["runs"][0]["val_auroc"], b["runs"][0]["val_auroc"])
        self.assertFalse(any(Path(out).glob("state_*.pt")))          # a finished run keeps its fit only
        with self.assertRaises(ValueError):
            Q.run(C.load(d), replace(TINY, hidden=17), runs=[(0, 0)], memory_check=False, resume_dir=out,
                  log=_quiet)
        os.makedirs(f"{work}/other")
        Path(f"{work}/other/stray.npy").write_bytes(b"x")
        with self.assertRaises(ValueError):
            Q.run(C.load(d), TINY, runs=[(0, 0)], memory_check=False, resume_dir=f"{work}/other", log=_quiet)

    def test_a_development_fit_is_resumed_by_the_scored_call(self):
        d, out = _dir(n=80), tempfile.mkdtemp() + "/seq"
        Q.run(C.load(d), TINY, runs=[(0, 0)], validation_only=True, memory_check=False, resume_dir=out, log=_quiet)
        calls = []
        real = Q.fit_run

        def counted(P, sp, *a, **k):
            calls.append((sp.repetition, sp.fold))
            return real(P, sp, *a, **k)

        with patch.object(Q, "fit_run", side_effect=counted):
            res = Q.run(C.load(d), TINY, runs=[(0, 0), (1, 0)], memory_check=False, resume_dir=out, log=_quiet)
        self.assertEqual(calls, [(1, 0)])
        self.assertTrue(all("auroc" in r for r in res["runs"]) and res["yaib_metric"]["n_runs"] == 2)

    def test_a_planned_peak_over_free_memory_is_refused_before_fitting(self):
        with patch.object(Q, "memory_plan", return_value={"need_gb": 9.0, "available_gb": 4.0, "fits": False}):
            with self.assertRaises(MemoryError):
                Q.run(C.load(_dir(n=30)), TINY, runs=[(0, 0)], log=_quiet)


def _lane_checkpoint(path: str, cfg: Q.SeqConfig, **meta) -> M.SeqModel:
    """A checkpoint as Forge's pretraining lane writes it (``train.save_checkpoint``)."""
    torch.manual_seed(3)
    model = M.SeqModel(cfg.architecture())
    base = {"schema": M.SCHEMA, "config": model.config, "sources": ["cinc2019"], "data_class": "open",
            "digest": "abc", "fingerprint": M.fingerprint(model)}
    base.update(meta)
    torch.save({"meta": base, "state": model.state_dict()}, path)
    return model


class PretrainedChecks(unittest.TestCase):
    def test_a_lane_checkpoint_starts_every_run_and_is_recorded(self):
        d = tempfile.mkdtemp()
        cfg = replace(TINY, schedule="gentle")
        model = _lane_checkpoint(f"{d}/enc.pt", cfg)
        state, info = Q.load_pretrained(f"{d}/enc.pt", cfg)
        self.assertEqual(info["data_class"], "open")
        self.assertLess(info["fingerprint_max_diff"], 1e-6)
        start = Q.model_for(cfg, 0, 0, state)
        for a, b in zip(start.state_dict().values(), model.state_dict().values()):
            self.assertTrue(torch.equal(a, b))
        res = Q.run(C.load(_dir(n=60)), cfg, runs=[(0, 0)], validation_only=True, memory_check=False,
                    pretrained=f"{d}/enc.pt", log=_quiet)
        self.assertEqual(res["model"]["pretrained"]["sha256"], Q.sha_file(f"{d}/enc.pt"))

    def test_a_checkpoint_this_copy_cannot_reproduce_is_refused(self):
        d = tempfile.mkdtemp()
        _lane_checkpoint(f"{d}/wrong.pt", TINY, fingerprint=[[0.0] * 30, [0.0] * 30])
        _lane_checkpoint(f"{d}/none.pt", TINY, fingerprint=None)
        _lane_checkpoint(f"{d}/schema.pt", TINY, schema="other/1")
        _lane_checkpoint(f"{d}/class.pt", TINY, data_class=None)
        for name in ("wrong", "none", "schema", "class"):
            with self.assertRaises(ValueError, msg=name):
                Q.load_pretrained(f"{d}/{name}.pt", TINY)
        _lane_checkpoint(f"{d}/ok.pt", TINY)
        with self.assertRaises(ValueError):
            Q.load_pretrained(f"{d}/ok.pt", replace(TINY, hidden=32))   # not the plan's architecture


class PlanChecks(unittest.TestCase):
    PLAN = {"feature_set": "rich", "seed": 1234, "reference": {"name": "-"},
            "configs": {"gru_a": {"learner": "sequence", "arch": "gru", "hidden": 64, "unbalanced": False,
                                  "pretrained": None},
                        "tree_a": {"num_leaves": 31}}}

    def test_a_sequence_configuration_runs_the_sequence_learner_with_the_same_outputs(self):
        cmd = S.command("/cohorts/eicu", self.PLAN, "gru_a", "0:0,0:1", "/work", "/store", "/o/r.json", 2,
                        validation="/work/validation/gru_a")
        self.assertEqual(cmd[1:4], ["-m", "backend.ml.yaib.sequence", "run"])
        for part in (["--runs", "0:0,0:1", "--validation-only"], ["--resume-dir", "/work/gru_a"],
                     ["--save-validation", "/work/validation/gru_a"], ["--hidden", "64"], ["--seed", "1234"]):
            self.assertTrue(any(cmd[i:i + len(part)] == part for i in range(len(cmd))), part)
        self.assertNotIn("--unbalanced", cmd)
        self.assertNotIn("--pretrained", cmd)
        self.assertNotIn("--feature-store", cmd)
        scored = S.command("/cohorts/eicu", self.PLAN, "gru_a", None, "/work", "/store", "/o/r.json", 2,
                           predictions="/p")
        self.assertNotIn("--validation-only", scored)
        self.assertIn("/work/gru_a", scored)                         # the development fits are resumed
        tree = S.command("/cohorts/eicu", self.PLAN, "tree_a", "0:0", "/work", "/store", "/o/t.json", 2)
        self.assertEqual(tree[1:3], ["-m", "backend.ml.yaib.bench"])
        bad = json.loads(json.dumps(self.PLAN))
        bad["configs"]["gru_a"]["num_leaves"] = 7
        with self.assertRaises(ValueError):
            S.command("/c", bad, "gru_a", None, "/w", "/s", "/o", 2)

    def test_the_cli_runs_what_the_plan_says(self):
        d, root = _dir(n=60), tempfile.mkdtemp()
        plan = {"feature_set": "rich", "seed": 1234, "reference": {"name": "-"},
                "configs": {"g": {"learner": "sequence", "hidden": 8, "max_epochs": 2, "patience": 1,
                                  "batch": 16}}}
        cmd = S.command(d, plan, "g", "0:0", f"{root}/work", f"{root}/store", f"{root}/r.json", 1,
                        validation=f"{root}/val")
        self.assertEqual(Q.main(cmd[3:]), 0)
        v = S.validation(Path(f"{root}/r.json"))
        self.assertEqual(set(v["val"]), {"0:0"})
        self.assertTrue(Path(f"{root}/val/val_r0_f0.parquet").exists())

    def test_yaib_final_scores_a_sequence_member_of_a_frozen_blend(self):
        plans = {"alloy": {"feature_set": "rich", "seed": 1234, "reference": {"name": "-"},
                           "configs": {"alloy": {"num_leaves": 127}}},
                 "gru_a": {**self.PLAN, "configs": {"gru_a": self.PLAN["configs"]["gru_a"]}}}
        selection = {"note": "chosen on validation AUROC only",
                     "plan": {"stage2_runs": "0:0,0:1", "min_gain": 0.001,
                              "reference": {"name": "alloy", "val_auroc": {"0:0": 0.80, "0:1": 0.81}}},
                     "ensemble": {"weights": {"alloy": 0.7, "gru_a": 0.3}, "plans": plans,
                                  "cross_fitted": {"0:0": 0.81, "0:1": 0.82}}}
        jobs = FIN.build_ensemble(selection, "/cohorts/eicu", "/work", "/store", "/preds", "/out/final.json")
        by = {j["name"]: j["cmd"] for j in jobs}
        self.assertEqual(by["gru_a"][1:3], ["-m", "backend.ml.yaib.sequence"])
        self.assertEqual(by["alloy"][1:3], ["-m", "backend.ml.yaib.bench"])
        self.assertIn("/preds/members/gru_a", by["gru_a"])
        self.assertNotIn("--runs", by["gru_a"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""The extension of December 2026: small deep networks (RQ7), every learned distribution in RQ2 (rq2x) and the fast
and small networks under disturbances (rq5x), with the networks for disturbances and the pilot study it needs."""
from __future__ import annotations

import importlib.util
import json
import random
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from conftest import random_instance, random_state
from mctsjssp.analysis.rq import (GROUPS, MATCHED, analyse, analyse_rq2x, analyse_rq5x, paired_tests, select_rows,
                                  time_to_targets)
from mctsjssp.env import FeatureTracker, State
from mctsjssp.experiments.config import load_config
from mctsjssp.experiments.design import job_seed, plan
from mctsjssp.instances.orlib import rq3_names, rq5_az_names, rq5_names, select_names
from mctsjssp.networks import build_model, make_inference, save_checkpoint

SMALL_GIN = {"hidden": 16, "gin_layers": 1, "mlp_hidden_layers": 1, "head_hidden": 16, "head_hidden_layers": 1}
SMALL_FFNN = {"hidden": 16, "hidden_layers": 1}
#: the result folders of the experiments that have run (25 Nov 2026): the extension must not move them
EXISTING = {"rq1": "rq1-0dbc859e", "rq2": "rq2-c5211bf5", "rq3": "rq3-627f09ef", "rq4": "rq4-972d6c55",
            "rq5": "rq5-d8cd2ac6", "rq6": "rq6-b71cd023", "fast": "fast-b5c6bddb",
            "sensitivity_c": "sensitivity_c-5fead424", "rules": "rules-482198e1"}


def pipeline(root):
    spec = importlib.util.spec_from_file_location("run_pipeline_module", root / "run_pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LevelsOnly:
    """Just what ``plan`` needs from the artifacts: tuned levels and the size of a network (from its name)."""

    def __init__(self, levels: dict):
        self.levels = levels

    def tuned_level(self, key: str) -> float:
        return self.levels[key]

    def model_size(self, model: str) -> tuple:
        import re
        n, m = re.search(r"(\d+)x(\d+)", model).groups()
        return int(n), int(m)


LEVELS = {"U": 1.0, "MWKR": 0.5, "LR": 0.0, "AZ": 0.75, "FIFO": 0.25, "MOR": 0.75, "SPT": 0.25,
          "FastLR": 0.5, "FastAZ": 0.0, "SmallLR": 0.25, "SmallAZ": 0.5}


# ------------------------------------------------------------------------------------- nothing is moved
def test_the_result_folders_of_the_finished_experiments_do_not_change(root):
    """base.yaml and the settings of study.yaml are unchanged, so every finished experiment keeps its folder."""
    module = pipeline(root)
    runner = module.Runner(yaml.safe_load((root / "study.yaml").read_text(encoding="utf-8")), dry_run=True)
    results = root / "results"
    for experiment, folder in EXISTING.items():
        # on the machine of the study: one of the folders that are there (study.yaml may hold other settings)
        found = sorted(p.name for p in results.glob(f"{experiment}-*")) if results.is_dir() else []
        assert runner.run_dir(experiment).name in (found or [folder]), experiment
    names = {runner.run_dir(e).name for e in ("rq2x", "rq5x")}
    assert len(names) == 2 and not names & set(EXISTING.values())


def test_base_configuration_lists_no_network_of_the_extension(root):
    base = load_config(root / "configs" / "base.yaml")
    assert not [n for n in base["models"] if n.startswith(("slr", "saz")) or ("_s0" in n and n.startswith("f"))]
    ext = load_config(root / "configs" / "extension.yaml")
    assert set(base["models"]) < set(ext["models"])
    assert {k: ext["models"][k] for k in base["models"]} == base["models"]            # nothing redefined


# --------------------------------------------------------------------------------------- small networks
def test_small_networks_of_extension_yaml(root):
    ext = load_config(root / "configs" / "extension.yaml")
    models = ext["models"]
    for size in ("6x6", "10x10", "15x15"):
        assert models[f"slr_{size}"]["kind"] == "gin" and models[f"slr_{size}"]["hparams"] == SMALL_GIN
        assert models[f"saz_{size}"]["kind"] == "ffnn" and models[f"saz_{size}"]["hparams"] == SMALL_FFNN
        assert models[f"saz_{size}"]["copies"] == "slr" and "copies" not in models[f"slr_{size}"]
    gin = build_model("gin", SMALL_GIN)
    assert sum(p.numel() for p in gin.policy_parameters()) == 929                  # deep GR: 26 977
    assert sum(p.numel() for p in build_model("gin", {}).policy_parameters()) == 26977
    for n, count in ((6, 1270), (10, 3386), (15, 7471)):
        assert sum(p.numel() for p in build_model("ffnn", {**SMALL_FFNN, "n": n, "m": n}).policy_parameters()) == count


def test_every_network_for_disturbances_is_listed_with_its_architecture(root):
    module = pipeline(root)
    models = load_config(root / "configs" / "extension.yaml")["models"]
    for sigma in module.DISTURBED_SIGMAS:
        for name in module.FINE_TUNED_X + module.FROM_SCRATCH_X:
            spec = models[f"{name}{module.sigma_tag(sigma)}"]
            nominal = models[name] if name in models else load_config(root / "configs" / "base.yaml")["models"][name]
            assert spec["sigma"] == sigma and spec["kind"] == nominal["kind"]
            assert spec.get("hparams") == nominal.get("hparams") and spec.get("copies") == nominal.get("copies")
    order = module.FROM_SCRATCH_X                                     # every teacher is trained before its pupil
    assert order.index("flr_15x15") < order.index("faz_6x6") and order.index("slr_15x15") < order.index("saz_6x6")


@pytest.mark.parametrize("n, m, steps", [(6, 6, 0), (6, 6, 17), (10, 5, 23), (15, 15, 120)])
def test_small_gin_batch_single_and_numpy_agree(n, m, steps):
    torch.manual_seed(3)
    model = build_model("gin", SMALL_GIN)
    model.train()
    for _ in range(3):                                                # batch-normalisation statistics
        x = torch.rand(8, n * m, 2)
        model.forward_batch(x, torch.full((8, n * m), n * m), torch.zeros(8, n, dtype=torch.long),
                            torch.ones(8, n, dtype=torch.bool))
    model.eval()
    inst = random_instance(n, m, seed=n * m + steps, low=1, high=99)
    state = random_state(inst, steps, seed=steps)
    tracker = FeatureTracker(inst).reset(state)
    mask = torch.zeros(1, n, dtype=torch.bool)
    mask[0, state.active] = True
    with torch.no_grad():
        logits, _ = model.forward_batch(torch.from_numpy(tracker.x.copy())[None],
                                        torch.from_numpy(tracker.mpred.copy())[None], torch.tensor([state.next_op]),
                                        mask)
    reference = logits[0, state.active].numpy()
    for backend in ("torch", "numpy"):
        assert np.allclose(make_inference(model, backend).logits(tracker, state), reference, atol=1e-5)
    infer = make_inference(model, "numpy")                            # incremental along a rollout
    rnd = random.Random(1)
    live, fresh = FeatureTracker(inst).reset(state), FeatureTracker(inst)
    infer.begin(live, state)
    while len(state.active) > 1:
        assert np.allclose(infer.rollout_logits(live, state), infer.logits(fresh.reset(state), state), atol=1e-4)
        state.step(rnd.choice(state.active))
        live.update(state)
        infer.advance(live, state)


def test_small_az_backends_agree(ft06):
    torch.manual_seed(4)
    model = build_model("ffnn", {**SMALL_FFNN, "n": 6, "m": 6})
    state = random_state(ft06, 9, 3)
    tracker = FeatureTracker(ft06).reset(state)
    torch_logits, torch_value = make_inference(model, "torch").evaluate(tracker, state)
    np_logits, np_value = make_inference(model, "numpy").evaluate(tracker, state)
    assert np.allclose(torch_logits, np_logits, atol=1e-5) and np_value == pytest.approx(torch_value, abs=1e-5)


# ----------------------------------------------------------------------------------- start of training
def _config(name: str, **extra):
    from mctsjssp.training.trainer import TrainConfig

    kind, hparams = ("gin", SMALL_GIN) if name.startswith("slr") else ("ffnn", SMALL_FFNN)
    n = int(name.split("_")[1].split("x")[0])
    return TrainConfig(name=name, kind=kind, n=n, m=n, hparams=dict(hparams), method="self_label",
                       self_label={"init": "curriculum", "teacher": {"ffnn": "lr", "fast_az": "flr"}},
                       validation_instances=4, seed=1, verbose=0, **extra)


def _trained(directory, kind: str, hparams: dict, n: int):
    hp = {**hparams, **({"n": n, "m": n} if kind == "ffnn" else {})}
    directory.mkdir(parents=True, exist_ok=True)
    save_checkpoint(directory / "best.pt", build_model(kind, hp), {"method": "self_label"})
    (directory / "summary.json").write_text("{}", encoding="utf-8")


def test_small_az_copies_the_small_gin_of_its_size_and_the_small_gin_grows(tmp_path):
    from mctsjssp.cli import _train_config
    from mctsjssp.training.self_label import SelfLabelTrainer

    models = tmp_path / "models"
    _trained(models / "slr_6x6", "gin", SMALL_GIN, 6)
    _trained(models / "lr_6x6", "gin", {}, 6)
    _trained(models / "slr_10x10", "gin", SMALL_GIN, 10)
    small_az = SelfLabelTrainer(_config("saz_6x6", teacher_family="slr"), models / "saz_6x6", log=lambda *_: None)
    assert small_az.teacher_path == models / "slr_6x6" / "best.pt"             # not the GIN of LR
    with pytest.raises(SystemExit, match="lr_6x6"):                         # without 'copies': the GIN of LR
        SelfLabelTrainer(_config("saz_6x6"), models / "x" / "saz_6x6", log=lambda *_: None)
    grown = SelfLabelTrainer(_config("slr_15x15"), models / "slr_15x15", log=lambda *_: None)
    assert grown.init_from == str(models / "slr_10x10" / "best.pt")          # the largest smaller size, same family
    ext = load_config(__import__("pathlib").Path(__file__).resolve().parents[1] / "configs" / "extension.yaml")
    assert _train_config(ext, "saz_10x10_s020").teacher_family == "slr"
    assert _train_config(ext, "saz_10x10_s020").hparams == SMALL_FFNN
    assert _train_config(ext, "slr_15x15").hparams == SMALL_GIN and _train_config(ext, "slr_15x15").teacher_family is None


# ------------------------------------------------------------------------------------------------ designs
def test_design_of_rq2x(root):
    cfg = load_config(root / "configs" / "experiments" / "rq2x.yaml")
    rq2 = load_config(root / "configs" / "experiments" / "rq2.yaml")
    rq3 = load_config(root / "configs" / "experiments" / "rq3.yaml")
    planned = plan(cfg, LevelsOnly(LEVELS))
    count = {}
    for p in planned:
        count[p.variant] = count.get(p.variant, 0) + 1
    assert count == {"FastLR": 82 * 6 * 5, "SmallLR": 82 * 6 * 5, "AZ[az_{size}]": 24 * 4 * 5,
                     "FastAZ": 24 * 6 * 5, "SmallAZ": 24 * 6 * 5}
    assert cfg["budgets"] == rq2["budgets"] and cfg["runs"] == rq2["runs"] and cfg["seed"] == rq2["seed"]
    az = [p for p in planned if p.variant.startswith("AZ")]
    assert {p.budget_label for p in az} == {"I25", "I50", "I200", "T50"} and {p.level for p in az} == {0.75}
    assert {p.instance for p in az} == set(rq3_names()) and {p.model for p in az} == {"az_6x6", "az_10x10", "az_15x15"}
    # the I100 and T200 runs of AZ come from RQ3: the same label, so the same keys and seeds
    from_rq3 = {p.key for p in plan(rq3, LevelsOnly(LEVELS)) if p.label == "AZ[az_{size}]@H0.75"}
    assert {p.key.replace("|I25|", "|I100|") for p in az if p.budget_label == "I25"} <= from_rq3
    assert job_seed(3, "ft06|AZ[az_{size}]@H0.75|I100|s0|r0") == job_seed(3, "ft06|AZ[az_{size}]@H0.75|I100|s0|r0")
    labels = {p.variant: p.label for p in planned}
    assert labels["FastLR"] == "FastLR@H0.5" and labels["SmallAZ"] == "SmallAZ@H0.5"     # each its own level
    assert {p.model for p in planned if p.variant == "SmallLR"} == {"slr_15x15"}
    assert {p.calibration for p in planned if p.variant == "FastAZ"} == {(6, 6), (10, 10), (15, 15)}
    keys = [s["level_key"] for s in cfg["entropy"]["selection"]["configurations"]]
    assert keys == ["FastLR", "FastAZ", "SmallLR", "SmallAZ"]
    for key in set(rq2["entropy"]["selection"]) - {"configurations"}:           # the same procedure as for GR
        assert cfg["entropy"]["selection"][key] == rq2["entropy"]["selection"][key]


def test_design_of_rq5x(root):
    cfg = load_config(root / "configs" / "experiments" / "rq5x.yaml")
    rq5 = load_config(root / "configs" / "experiments" / "rq5.yaml")
    planned = plan(cfg, LevelsOnly(LEVELS))
    for key in ("instances", "budgets", "stochastic", "runs", "seed"):
        assert cfg[key] == rq5[key], key
    per = {}
    for p in planned:
        per.setdefault(p.variant, []).append(p)
    assert len(per["FIFO"]) == 18 * 2 * 5 and {p.level for p in per["FIFO"]} == {0.25}
    for family, instances, level in (("FastLR", 18, 0.5), ("SmallLR", 18, 0.25), ("FastAZ", 6, 0.0),
                                     ("SmallAZ", 6, 0.5)):
        for variant in (family, f"{family}-FT", f"{family}-SC"):
            assert len(per[variant]) == instances * 2 * 5, variant
            assert {p.level for p in per[variant]} == {level}                  # the level of N for FT and SC
    assert {p.model for p in per["FastLR-SC"]} == {"../scratch/models/flr_15x15_s010",
                                                   "../scratch/models/flr_15x15_s020"}
    assert {p.instance for p in per["SmallAZ-FT"]} == set(rq5_az_names())
    assert {p.instance for p in per["FastLR"]} == set(rq5_names())
    assert len(planned) == 180 + 2 * 3 * 180 + 2 * 3 * 60


def test_a_configuration_can_run_budgets_of_its_own(root):
    cfg = load_config(root / "configs" / "experiments" / "rq2x.yaml")
    cfg["configurations"] = [{"name": "U", "budgets": [{"time": 200}]}, {"name": "MWKR", "entropy": 0.5}]
    planned = plan(cfg)
    assert {p.budget_label for p in planned if p.name == "U"} == {"T200"}
    assert {p.budget_label for p in planned if p.name == "MWKR"} == {"I25", "I50", "I100", "I200", "T50", "T200"}


# ------------------------------------------------------------------------------------------------ analysis
def _row(experiment, instance, label, config, variant, level, budget, run, gap, size_class="small", n=10, m=10,
         sigma=None, **extra):
    seconds = {"I25": 0.01, "I50": 0.02, "I100": 0.04, "I200": 0.08, "T50": 0.02, "T200": 0.08}[budget]
    if config in ("LR", "AZ") and budget.startswith("I"):
        seconds *= 4                                                   # a network costs more per iteration
    return {"experiment": experiment, "key": f"{instance}|{label}|{budget}|s{sigma or 0}|r{run}", "instance": instance,
            "family": "la", "size_class": size_class, "n": n, "m": m, "n_ops": n * m, "label": label, "config": config,
            "variant": variant, "level": level, "budget": budget, "budget_kind": "iterations" if budget[0] == "I"
            else "time", "run": run, "gap": gap, "makespan": 100 + gap, "bks": 100, "best_rollout_makespan": 100 + gap,
            "best_rollout_gap": gap, "iterations_per_decision": float(budget[1:]) if budget[0] == "I" else 10.0,
            "time_per_decision": seconds, "train_size": None, "sigma": sigma or 0.0, **extra}


BUDGET_GAIN = {"I25": 3.0, "I50": 2.0, "I100": 1.0, "I200": 0.0, "T50": 2.5, "T200": 1.5}


def rq2x_frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    matched = rq3_names()[:10]
    others = [n for n in select_names("all") if n not in rq3_names()][:6]
    fixed = {"U": ("U", "U", 1.0, 7.0), "MWKR@H0.5": ("MWKR", "MWKR", 0.5, 5.0),
             "FIFO@H0.25": ("FIFO", "FIFO", 0.25, 4.0), "MOR@H0.75": ("MOR", "MOR", 0.75, 6.0),
             "SPT@H0.25": ("SPT", "SPT", 0.25, 9.0)}
    gr = {"LR[lr_15x15]@H0": ("rq2", "LR", "LR[lr_15x15]", 0.0, 3.0), "FastLR@H0.5": ("rq2x", "LR", "FastLR", 0.5, 3.5),
          "SmallLR@H0.25": ("rq2x", "LR", "SmallLR", 0.25, 2.5)}
    az = {"AZ[az_{size}]@H0.75": ("rq2x", "AZ", "AZ[az_{size}]", 0.75, 6.5), "FastAZ@H0": ("rq2x", "AZ", "FastAZ", 0.0, 3.8),
          "SmallAZ@H0.5": ("rq2x", "AZ", "SmallAZ", 0.5, 5.5)}
    rows = []
    for i, inst in enumerate(matched + others):
        size_class = "small" if i % 2 else "medium"
        for budget, gain in BUDGET_GAIN.items():
            for run in range(2):
                noise = lambda: rng.normal(0, 0.2) + 0.1 * i       # noqa: E731
                for label, (config, variant, level, base) in fixed.items():
                    exp = "rq2" if config in ("U", "MWKR") else "rules"
                    rows.append(_row(exp, inst, label, config, variant, level, budget, run, base + gain + noise(),
                                     size_class))
                for label, (exp, config, variant, level, base) in gr.items():
                    rows.append(_row(exp, inst, label, config, variant, level, budget, run, base + gain + noise(),
                                     size_class))
                if inst not in matched:
                    continue
                for label, (exp, config, variant, level, base) in az.items():
                    if variant.startswith("AZ[") and budget in ("I100", "T200"):
                        exp = "rq3"                                          # AZ: I100 and T200 come from RQ3
                    rows.append(_row(exp, inst, label, config, variant, level, budget, run, base + gain + noise(),
                                     size_class))
                rows.append(_row("rq3", inst, "MWKR@H0", "MWKR", "MWKR", 0.0, budget, run, 99.0, size_class))
    return pd.DataFrame(rows)


VALIDATION = {"U": {"best": 1.0, "scores": {"1.0": 1.464}}, "MWKR": {"best": 0.5, "scores": {"0.5": 1.408}},
              "FIFO": {"best": 0.25, "scores": {"0.25": 1.379}}, "MOR": {"best": 0.75, "scores": {"0.75": 1.431}},
              "SPT": {"best": 0.25, "scores": {"0.25": 1.512}}, "LR": {"best": 0.0, "scores": {"0.0": 1.387}}}


def test_rq2x_takes_of_rq3_only_the_runs_of_az_and_counts_a_run_once():
    frame = rq2x_frame()
    doubled = pd.concat([frame, frame[frame["experiment"] == "rq2x"].head(5)], ignore_index=True)
    rows = select_rows(doubled, "rq2x")
    assert len(rows) == len(frame) - (frame["label"] == "MWKR@H0").sum()      # RQ3's MWKR runs left out
    az = rows[rows["variant"] == "AZ[az_{size}]"]
    assert set(az["budget"]) == set(BUDGET_GAIN) and set(az.loc[az["experiment"] == "rq3", "budget"]) == {"I100", "T200"}
    assert not rows["key"].duplicated().any()
    assert len(select_rows(frame, "rq2")) == len(frame)                       # other experiments: untouched


def test_rq2x_analysis():
    frame = select_rows(rq2x_frame(), "rq2x")
    out = analyse(frame, "rq2x", entropy_levels=VALIDATION)
    assert out["validation"].iloc[0]["distribution"] == "FIFO"                # best fixed on the validation instances
    best = out["tests_best_fixed"]
    assert set(best["reference"]) == {"FIFO"} and set(best["second"]) == {"FIFO@H0.25"}
    learned = {"LR[lr_15x15]@H0", "FastLR@H0.5", "SmallLR@H0.25", "AZ[az_{size}]@H0.75", "FastAZ@H0", "SmallAZ@H0.5"}
    assert set(best["first"]) == learned
    assert set(best.loc[best["first"].str.startswith(("AZ", "FastAZ", "SmallAZ")), "group"]) == {MATCHED}
    assert set(best.loc[best["first"] == "FastLR@H0.5", "group"]) == {"all", "small", "medium", MATCHED}
    one = paired_tests(frame, [("FastLR@H0.5", "FIFO@H0.25")], "gap", GROUPS + (MATCHED,), holm_over="budgets")
    mine = best[best["first"] == "FastLR@H0.5"].drop(columns="reference").reset_index(drop=True)
    pd.testing.assert_frame_equal(mine, one.reset_index(drop=True))          # its own Holm family of budgets
    assert set(out["tests_u"]["second"]) == {"U"}
    n = best[(best["first"] == "SmallAZ@H0.5") & (best["budget"] == "I25")]["n"].iloc[0]
    assert n == 10                                                            # AZ-type: the matched instances only
    rq7 = out["tests_rq7"]
    assert set(rq7["comparison"]) == {"SmallLR vs GR", "FastLR vs GR", "SmallLR vs FastLR", "SmallAZ vs AZ",
                                      "FastAZ vs AZ", "SmallAZ vs FastAZ"}
    small = rq7[(rq7["comparison"] == "SmallLR vs GR") & (rq7["group"] == "all")]
    assert (small["median_diff"] < 0).all() and small["significant"].all()    # small GR better in this frame
    ttt = out["time_to_target"].set_index(["label", "target"])
    assert set(out["time_to_target"]["target"]) == {"best fixed (FIFO)", "U"}
    gr = ttt.loc[("LR[lr_15x15]@H0", "best fixed (FIFO)")]                   # GR: 3.0 + gain vs FIFO at I200: 4.0
    assert gr["reached"] and 75 <= gr["iterations_per_decision"] <= 125 and gr["instances"] == 16
    assert not ttt.loc[("AZ[az_{size}]@H0.75", "best fixed (FIFO)")]["reached"]            # never as good
    assert ttt.loc[("AZ[az_{size}]@H0.75", "U")]["reached"]
    assert ttt.loc[("FastAZ@H0", "U")]["instances"] == 10
    summary = out["time_to_target_summary"].set_index(["label", "target"])
    assert summary.loc[("AZ[az_{size}]@H0.75", "best fixed (FIFO)"), "share_reached"] == 0
    assert summary.loc[("SmallLR@H0.25", "U"), "share_reached"] == 1
    assert set(out["summary_matched"]["group"]) == {MATCHED}
    assert not out["friedman"].empty and not out["friedman_matched"].empty


def rq5x_frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    labels = {"U": ("rq5", "U", "U", 9.0), "MWKR@H0.5": ("rq5", "MWKR", "MWKR", 8.0), "FIFO@H0.25": ("rq5x", "FIFO", "FIFO", 7.0)}
    for base, cfg, exp, shift in (("LR", "LR", "rq5", 6.0), ("AZ", "AZ", "rq5", 8.5), ("FastLR", "LR", "rq5x", 6.5),
                                  ("SmallLR", "LR", "rq5x", 6.2), ("FastAZ", "AZ", "rq5x", 7.5),
                                  ("SmallAZ", "AZ", "rq5x", 8.0)):
        for variant, extra in ((base, 0.0), (f"{base}-FT", -0.3), (f"{base}-SC", 0.2)):
            labels[f"{variant}@H0"] = (exp, cfg, variant, shift + extra)
    for i, inst in enumerate(rq5_names()[:8]):
        for sigma in (0.1, 0.2):
            for label, (exp, cfg, variant, shift) in labels.items():
                for run in range(2):
                    gap = shift + 10 * sigma + rng.normal(0, 0.1) + 0.1 * i
                    rows.append(_row(exp, inst, label, cfg, variant, 0.0, "T200", run, gap, sigma=sigma,
                                     realised_gap=gap, realised_std_pct=1.0 + sigma, realised_increase=sigma * 5))
    return pd.DataFrame(rows)


def test_rq5x_analysis():
    frame = select_rows(rq5x_frame(), "rq5x")
    out = analyse(frame, "rq5x")
    training = out["tests_training"]
    for base in ("LR", "AZ", "FastLR", "SmallLR", "FastAZ", "SmallAZ"):
        pairs = set(zip(training["first"], training["second"]))
        assert (f"{base}-FT@H0", f"{base}@H0") in pairs and (f"{base}-FT@H0", f"{base}-SC@H0") in pairs
    assert set(out["tests_robustness"]["second"]) == {"U", "MWKR@H0.5", "FIFO@H0.25"}
    rq7 = out["tests_rq7"]
    assert ("SmallLR-FT@H0", "LR-FT@H0") in set(zip(rq7["first"], rq7["second"]))
    assert ("FastAZ@H0", "AZ@H0") in set(zip(rq7["first"], rq7["second"]))
    assert set(out["summary"]["sigma"]) == {0.1, 0.2}


def test_robustness_tests_cover_every_family_found():
    from mctsjssp.training.robustness import tests

    rows = []
    for i in range(8):
        for family, variant, value in (("U", "-", 1.6), ("MWKR", "-", 1.5), ("FLR", "N", 1.4), ("FLR", "FT", 1.35),
                                       ("SAZ", "N", 1.45), ("SAZ", "SC", 1.44)):
            rows.append({"sigma": 0.1, "size": "6x6", "family": family, "variant": variant, "instance": f"v{i}",
                         "greedy_realised": value + i * 0.01 + (0.001 * i if variant == "FT" else 0),
                         "sampled_realised": value + 0.02})
    table = tests(pd.DataFrame(rows))
    assert set(table["family"]) == {"FLR", "SAZ"}
    assert ("FT", "N") in set(zip(table["first"], table["second"]))


# ------------------------------------------------------------------------------------------------ pipeline
def test_pipeline_steps_of_the_extension(root):
    out = subprocess.run([sys.executable, "run_pipeline.py", "--dry-run", "--steps",
                          "pilot_x,train_x,disturbed_x,rq2x,rq5x,analyse"],
                         cwd=root, capture_output=True, text=True, check=True).stdout
    lines = [" ".join(part.split()) for part in out.split(">>> ")]         # one command each (long values wrap)
    assert any("pilot --config configs/pilot_extension.yaml" in l for l in lines)
    assert "--set pilot.workers=" in out and "--set pilot.available_hours=" in out
    train = next(l for l in lines if "train --config configs/extension.yaml --model slr_6x6" in l)
    assert train.index("slr_15x15") < train.index("saz_6x6")
    assert any("training-report --config configs/extension.yaml" in l for l in lines)
    ft = next(l for l in lines if "train --config configs/extension.yaml --model flr_15x15_s010" in l)
    assert "--model saz_15x15_s020" in ft and "scratch" not in ft
    sc = next(l for l in lines if "--model flr_6x6_s010" in l)
    assert "paths.artifacts=artifacts/scratch" in sc and "training.reference_models=artifacts/models" in sc
    assert sc.index("--model flr_15x15_s010") < sc.index("--model faz_6x6_s010")
    assert sc.index("--model slr_15x15_s020") < sc.index("--model saz_6x6_s020")
    rob = next(l for l in lines if "robustness --config configs/extension.yaml" in l)
    assert all(f"--family {f}" in rob for f in ("flr", "faz", "slr", "saz")) and "--suffix _x" in rob
    assert any("disturbed-report --config configs/extension.yaml --extension" in l for l in lines)
    sel = [l for l in lines if "select-entropy --config configs/experiments/rq2x.yaml" in l]
    assert len(sel) == 2 and all("--missing" in l for l in sel)              # rq2x, and again (kept) before rq5x
    assert any("run --config configs/experiments/rq2x.yaml" in l for l in lines)
    assert any("run --config configs/experiments/rq5x.yaml" in l for l in lines)
    rq2x = [l for l in lines if "analyse --config configs/experiments/rq2x.yaml" in l]
    assert len(rq2x) == 2 and all(all(f"results of {e}" in l for e in ("rq2", "rules", "rq3")) for l in rq2x)
    rq5x = [l for l in lines if "analyse --config configs/experiments/rq5x.yaml" in l]
    assert len(rq5x) == 2 and all("results of rq5" in l and "results of rq2" not in l for l in rq5x)
    rules = next(l for l in lines if "analyse --config configs/experiments/rules.yaml" in l)
    assert "results of rq2" in rules and "results of rq3" not in rules
    assert "fastgr" not in out
    study = (root / "study.yaml").read_text(encoding="utf-8")
    order = [study.index(f"- {step}") for step in ("pilot_x", "train_x", "disturbed_x", "rq2x", "rq5x")]
    assert order == sorted(order)


def test_rq2x_stops_before_the_runs_if_a_network_is_missing(root, tmp_path):
    module = pipeline(root)
    runner = module.Runner({}, dry_run=False)
    runner.artifacts_dir = lambda: tmp_path
    with pytest.raises(SystemExit, match="slr_15x15"):
        runner._check_networks(module.NEEDED_X, "rq2x")


# ----------------------------------------------------------------------------------------------- pilot
def test_pilot_times_every_network_on_its_own(root):
    from mctsjssp.experiments.pilot import _key, family_of, model_spec

    assert family_of("lr_15x15") == "lr" and family_of("../scratch/models/flr_15x15_s010") == "flr"
    assert family_of("saz_10x10_s020") == "saz" and family_of(None) is None
    ext = load_config(root / "configs" / "pilot_extension.yaml")
    assert model_spec(ext, "../scratch/models/slr_6x6_s010")["hparams"] == SMALL_GIN
    assert model_spec(ext, "slr_15x15")["hparams"] == SMALL_GIN and model_spec(ext, "lr_15x15") == ext["models"]["lr_15x15"]
    planned = plan(load_config(root / "configs" / "experiments" / "rq2x.yaml"), tuned_levels=LEVELS)
    keys = {_key(p) for p in planned}
    gr_type = {(k[0], k[1]) for k in keys if k[0] == "LR"}
    assert gr_type == {("LR", "flr"), ("LR", "slr")}                         # fast and small GR timed apart
    assert ("AZ", "faz", (6, 6), False, True) in keys                        # fast AZ greedy at its level 0
    assert ("AZ", "az", (10, 10), False, False) in keys                      # AZ sampled at 0.75
    labels = {p.label for p in planned}
    assert "SmallLR@H0.25" in labels and "FastAZ@H0" in labels               # the levels chosen so far
    assert {p.level for p in plan(load_config(root / "configs" / "experiments" / "rq2x.yaml"))} == {0.5}


def test_pilot_configuration_of_the_extension(root):
    cfg = load_config(root / "configs" / "pilot_extension.yaml")
    pilot = cfg["pilot"]
    assert pilot["out"] == "pilot_x" and pilot["designs"] == ["experiments/rq2x.yaml", "experiments/rq5x.yaml"]
    assert pilot["table_instances"] == ["ft06", "la01", "ft10", "la36", "la31", "yn1", "swv11"]   # Table 4.3
    assert len(pilot["table_configurations"]) == 11
    module = pipeline(root)
    planned_networks = {str(n).split("/")[-1] for n in pilot["training_plan"]}
    expected = set(module.SMALL) | {f"{n}{module.sigma_tag(s)}" for s in module.DISTURBED_SIGMAS
                                    for n in module.FINE_TUNED_X + module.FROM_SCRATCH_X}
    assert planned_networks == expected and len(pilot["training_plan"]) == 6 + 16 + 24
    assert set(pilot["training_models"]) <= set(cfg["models"])


@pytest.mark.slow
def test_pilot_of_the_extension_end_to_end(root, tmp_path):
    """A reduced pilot: one design of one instance, the table on one instance, one self-labelling iteration."""
    from mctsjssp.cli import main

    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "d.yaml").write_text(yaml.safe_dump({
        "inherits": str(root / "configs" / "base.yaml"), "experiment": "d", "instances": ["ft06"],
        "budgets": [{"iterations": 5}, {"time": 50}], "runs": 1,
        "configurations": [{"name": "U"}, {"name": "LR", "label": "SmallLR", "model": "slr_6x6", "entropy": 0.0},
                           {"name": "AZ", "label": "SmallAZ", "model": "saz_6x6", "entropy": 0.5}]}))
    (tmp_path / "pilot.yaml").write_text(yaml.safe_dump({
        "inherits": str(root / "configs" / "extension.yaml"),
        "paths": {"data": str(root / "data" / "orlib"), "artifacts": str(tmp_path / "artifacts"),
                  "results": str(tmp_path / "results")},
        "training": {"validation_instances": 4, "self_label": {"instances": 2, "samples": 2, "epochs": 1,
                                                              "teacher_instances": 3, "teacher_epochs": 1,
                                                              "validation_samples": 1,
                                                              "teacher": {"ffnn": "lr", "fast_az": "flr"}}},
        "pilot": {"out": "pilot_x", "designs": ["experiments/d.yaml"], "iterations": 3, "repeats": 1,
                  "depths": [0.0, 0.5], "workers": 1, "reductions": False, "fast_networks": False,
                  "self_play_training": False, "table_instances": ["ft06"],
                  "table_configurations": [{"label": "U", "name": "U"},
                                           {"label": "SmallGR", "name": "LR", "model": "slr_15x15"},
                                           {"label": "SmallAZ", "name": "AZ", "model": "saz_{size}"}],
                  "training_models": ["saz_6x6"], "training_plan": ["saz_6x6", "scratch/saz_6x6_s010"]}}))
    assert main(["pilot", "--config", str(tmp_path / "pilot.yaml")]) == 0
    out = tmp_path / "results" / "pilot_x"
    timing = pd.read_csv(out / "timing.csv")
    assert set(zip(timing["configuration"], timing["network"])) >= {("LR", "slr"), ("AZ", "saz"), ("U", "-")}
    table = pd.read_csv(out / "iteration_table.csv")
    assert {"U", "SmallGR", "SmallAZ", "SmallGR/U"} <= set(table.columns)
    timed = pd.read_csv(out / "self_labelling.csv")
    assert timed.loc[0, "teacher"] == "slr" and timed.loc[0, "seconds_teacher"] > 0
    assert timed.loc[0, "seconds_per_iteration"] > 0
    plan_table = pd.read_csv(out / "training_plan.csv")
    assert list(plan_table["network"]) == ["saz_6x6", "scratch/saz_6x6_s010", "total"]
    assert not (tmp_path / "artifacts_pilot").exists()                       # the scratch folder is removed


@pytest.mark.slow
def test_small_networks_train_and_record_their_time(root, tmp_path):
    """The small GIN of 6 x 6 from random weights, then the small AZ network that copies it: both record the whole
    time of their training, the copy of the teacher included."""
    from mctsjssp.cli import main

    (tmp_path / "ext.yaml").write_text(yaml.safe_dump({
        "inherits": str(root / "configs" / "extension.yaml"),
        "paths": {"data": str(root / "data" / "orlib"), "artifacts": str(tmp_path / "artifacts"),
                  "results": str(tmp_path / "results")},
        "training": {"method": "self_label", "validation_instances": 4, "verbose": 0,
                     "self_label": {"instances": 2, "samples": 2, "epochs": 1, "iterations": 2, "patience": None,
                                    "teacher_instances": 3, "teacher_epochs": 1, "validation_samples": 1,
                                    "init": "curriculum", "teacher": {"ffnn": "lr", "fast_az": "flr"}}}}))
    assert main(["train", "--config", str(tmp_path / "ext.yaml"), "--model", "slr_6x6", "--model", "saz_6x6"]) == 0
    small_gin = json.loads((tmp_path / "artifacts" / "models" / "slr_6x6" / "summary.json").read_text())
    small_az = json.loads((tmp_path / "artifacts" / "models" / "saz_6x6" / "summary.json").read_text())
    assert small_gin["config"]["hparams"] == SMALL_GIN and small_gin["teacher"] is None
    assert small_az["teacher"].endswith("slr_6x6/best.pt") or small_az["teacher"].endswith("slr_6x6\\best.pt")
    for summary in (small_gin, small_az):
        timing = summary["timing"]
        assert timing["seconds_total"] >= timing["seconds_iterations"] > 0
        assert timing["workers"] == 1 and timing["host"]
    assert small_az["timing"]["seconds_teacher"] > 0 and small_gin["timing"]["seconds_teacher"] == 0
    history = json.loads((tmp_path / "artifacts" / "models" / "saz_6x6" / "history.json").read_text())
    assert {"seconds_sample", "seconds_fit", "seconds_validate"} <= set(history[0])

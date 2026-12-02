"""Pilot study (Section 3.6.3): the time per iteration of every configuration, converted into hours.

The rollouts dominate the cost of the search, and a rollout from a state with ``r`` unscheduled operations
takes about ``a + b * r`` seconds.  The pilot study measures the time per iteration of every configuration
on one instance of every size at several depths of the schedule, fits ``a`` and ``b``, and adds up the time
of every run of the design of Table 3.6:

* iteration budget of ``B`` iterations: ``sum over the decisions of B * (a + b * r)``;
* time budget T_N: every decision takes the time that U needs for N iterations, or the time of one iteration
  of the configuration if that is longer (an iteration that has started is completed).

Every network is timed on its own: the coefficients belong to the distribution, the family of its network (the
prefix of the network's name: ``lr``, ``flr``, ``slr``, ``az``, ``faz``, ``saz``), the size of the instance and the
setting (static or with disturbances), and to whether the distribution is greedy (entropy level 0) or sampled,
because sampling from a softmax costs more than taking its maximum.  The level of a configuration with
``entropy: tuned`` is the level chosen on the validation instances when it is known (artifacts/entropy_levels.json),
otherwise 0.5.

If the design does not fit the time available, the reductions of Section 3.6.3 are costed in their order:
RQ4 with the 6 x 6 and 15 x 15 networks only, RQ3 with the entropy levels 0 and 0.5 only, and the largest
iteration budget of LR on a subset of the large instances.

The cost of a rollout does not depend on the weights of a network, so the pilot study can run before
anything is trained: untrained networks of the same architecture are timed where no checkpoint exists.

Optional tables (the pilot of the extension, configs/pilot_extension.yaml):

* ``iteration_table`` (``pilot.table_instances`` x ``pilot.table_configurations``): the time of one iteration at the
  first decision of each instance, for every distribution (Table 4.3 of the thesis);
* ``self_labelling`` (``pilot.training_models``): one iteration of self-labelling of every network to be trained,
  timed with the workers of the study in a scratch folder (the copy of a teacher and the reference of a network for
  disturbances included), with the estimated minutes of its whole training for 20 and 50 iterations.
"""
from __future__ import annotations

import random
import re
import shutil
import statistics
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ..distributions.fixed import FIXED_RULES, MWKRRollout, UniformRollout, make_rule_rollout
from ..distributions.learned import make_learned_rollout
from ..env.model import State
from ..instances.instance import Instance
from ..instances.orlib import EXPECTED_SIZE, load_orlib
from ..mcts.evaluation import make_return
from ..mcts.uct import UCTSearch
from ..networks.checkpoint import build_model, save_checkpoint
from ..networks.inference import make_inference
from .artifacts import Artifacts
from .config import get, load_config
from .design import Planned, plan

_FAMILY = re.compile(r"(.+?)_\d+x\d+")
_SIGMA = re.compile(r"_s\d{3}$")


def family_of(model: Optional[str]) -> Optional[str]:
    """Family of a network: the prefix of its name (``lr_15x15`` -> ``lr``, ``../scratch/models/flr_15x15_s010`` ->
    ``flr``); None for the fixed distributions."""
    if not model:
        return None
    base = Path(str(model)).name
    match = _FAMILY.match(base)
    return match.group(1) if match else base


def model_spec(cfg: dict, model: Optional[str]) -> dict:
    """The entry of a network under 'models' (a network for disturbances falls back to its nominal twin)."""
    models = cfg.get("models") or {}
    if not model:
        return {}
    base = Path(str(model)).name
    return dict(models.get(base) or models.get(_SIGMA.sub("", base)) or {})


def _state_at_depth(inst: Instance, fraction: float, seed: int) -> State:
    state = State(inst)
    rnd = random.Random(seed)
    for _ in range(int(fraction * inst.n_ops)):
        state.step(rnd.choice(state.active))
    return state


def time_per_iteration(inst: Instance, policy, depths=(0.0, 0.25, 0.5, 0.75), iterations: int = 30,
                       repeats: int = 3, seed: int = 0, sigma: Optional[float] = None,
                       max_seconds: float = 5.0) -> dict:
    """Seconds per UCT iteration as a function of the number of unscheduled operations: ``a + b * r``."""
    points = []
    for fraction in depths:
        state = _state_at_depth(inst, fraction, seed)
        if len(state.active) < 2:
            continue
        samples = []
        for r in range(repeats):
            search = UCTSearch(policy, make_return(inst, sigma, seed + r), seed=seed + r)
            search.start(state)
            done, t0 = 0, time.perf_counter()
            while done < iterations and (done < 3 or time.perf_counter() - t0 < max_seconds):
                search.run_iterations(state, 1)
                done += 1
            samples.append((time.perf_counter() - t0) / done)
        points.append((inst.n_ops - state.n_done, statistics.median(samples)))
    r_values = np.array([p[0] for p in points], dtype=float)
    t_values = np.array([p[1] for p in points], dtype=float)
    if len(points) >= 2:
        b, a = np.polyfit(r_values, t_values, 1)
        a, b = max(float(a), 0.0), max(float(b), 0.0)
    else:
        a, b = 0.0, float(t_values[0] / max(r_values[0], 1.0))
    return {"a": a, "b": b, "points": points}


def _inference_for(model: Optional[str], name: str, size: tuple, artifacts: Artifacts, backend: str):
    """The trained network if it exists, otherwise an untrained network of the same architecture."""
    if model and artifacts.has_model(model):
        return artifacts.inference(model)
    spec = model_spec(artifacts.cfg, model)
    kind = spec.get("kind") or ("gin" if name == "LR" else "ffnn")
    hparams = {**dict(get(artifacts.cfg, f"training.networks.{kind}", {}) or {}), **dict(spec.get("hparams") or {})}
    if kind in ("ffnn", "fast_az"):
        hparams.update(n=size[0], m=size[1])
    return make_inference(build_model(kind, hparams), backend)


def _policy_for(name: str, size: tuple, model: Optional[str], artifacts: Artifacts, backend: str,
                greedy: bool = False):
    """The distribution as it is timed: greedy (level 0) or sampled (level 0.5)."""
    if name == "U":
        return UniformRollout()
    if name == "MWKR":
        return MWKRRollout(0.0) if greedy else MWKRRollout(0.5, 0.02)
    if name in FIXED_RULES:
        return make_rule_rollout(name, 0.0, None) if greedy else make_rule_rollout(name, 0.5, 0.02)
    infer = _inference_for(model, name, size, artifacts, backend)
    return make_learned_rollout(name, infer, 0.0 if greedy else 0.5, None if greedy else 1.0)


def _key(p: Planned) -> tuple:
    """Timing key of a planned run: distribution, network family, instance size, disturbed, greedy."""
    greedy = p.name != "U" and p.level is not None and p.level <= 0.0
    return p.name, family_of(p.model), EXPECTED_SIZE[p.instance], bool(p.sigma), greedy


def run_seconds(p: Planned, coeff: dict, n_ops: int) -> float:
    """Estimated time of one planned run."""
    stochastic = bool(p.sigma)
    a, b = coeff[_key(p)]
    remaining = np.arange(n_ops, 0, -1, dtype=float)
    per_iteration = a + b * remaining
    if p.budget_kind == "iterations":
        return float(p.budget_value * per_iteration.sum())
    a_u, b_u = coeff[("U", None, EXPECTED_SIZE[p.instance], stochastic, False)]
    t_ref = p.budget_value * float((a_u + b_u * remaining).mean())          # T_N of the instance
    return float(np.maximum(t_ref, per_iteration).sum())


def known_levels(artifacts: Artifacts) -> dict:
    """{level key: level} of the levels chosen so far (artifacts/entropy_levels.json)."""
    return {k: float(v["best"]) for k, v in artifacts.entropy_levels.data.items() if isinstance(v, dict) and "best" in v}


def pilot_study(cfg: dict, log: Callable[[str], None] = print) -> dict:
    """Measure and cost the designs listed under ``pilot.designs``; returns tables as DataFrames."""
    pcfg = cfg.get("pilot", {})
    artifacts = Artifacts(cfg, log)
    backend = cfg.get("inference_backend", "numpy")
    config_dir = Path(cfg["_file"]).resolve().parent
    levels = known_levels(artifacts)
    designs = {}
    for rel in pcfg.get("designs", []):
        dcfg = load_config(config_dir / rel)
        designs[dcfg["experiment"]] = plan(dcfg, artifacts=None, tuned_levels=levels)
    instances = load_orlib(data_dir=cfg["paths"]["data"])
    depths = tuple(pcfg.get("depths", (0.0, 0.25, 0.5, 0.75)))
    iterations, repeats, seed = int(pcfg.get("iterations", 30)), int(pcfg.get("repeats", 3)), int(cfg.get("seed", 0))

    # one measurement per (configuration, network family, instance size, static or stochastic, greedy or sampled)
    needed = {_key(p) for runs in designs.values() for p in runs}
    needed |= {("U", None, size, st, False) for _, _, size, st, _ in needed}
    representative = {}
    for name in instances:
        representative.setdefault(EXPECTED_SIZE[name], name)
    models_of: dict = {}                                  # family -> {training size: model name}
    for runs in designs.values():
        for p in runs:
            if p.model:
                models_of.setdefault(family_of(p.model), {}).setdefault(p.calibration, p.model)
    coeff, timing_rows = {}, []
    for key in sorted(needed, key=lambda k: (k[0], k[1] or "", k[2], k[3], k[4])):
        name, family, size, stochastic, greedy = key
        inst = instances[representative[size]]
        model = None
        if family is not None:                            # a network of this size, else any of the family (GIN)
            options = models_of.get(family, {})
            model = options.get(size) or next(iter(options.values()), None)
        policy = _policy_for(name, size, model, artifacts, backend, greedy)
        fit = time_per_iteration(inst, policy, depths, iterations, repeats, seed=seed,
                                 sigma=0.1 if stochastic else None)
        coeff[key] = (fit["a"], fit["b"])
        first = fit["a"] + fit["b"] * inst.n_ops
        timing_rows.append({"configuration": name, "network": family or "-", "size": f"{size[0]}x{size[1]}",
                            "stochastic": stochastic, "greedy": greedy, "instance": inst.name,
                            "ms_per_iteration_first_decision": first * 1e3,
                            "ms_per_iteration_mid_schedule": (fit["a"] + fit["b"] * inst.n_ops / 2) * 1e3,
                            "a_seconds": fit["a"], "b_seconds_per_operation": fit["b"]})
        log(f"  {name:5s} {family or '-':4s} {size[0]:2d}x{size[1]:<2d} {'stochastic' if stochastic else 'static    '} "
            f"{'greedy ' if greedy else 'sampled'} {first * 1e3:9.3f} ms per iteration at the first decision")
    # the fast networks as rollout distributions (not part of the main design; timed for comparison)
    if pcfg.get("fast_networks", True):
        models = cfg.get("models") or {}
        fast_lr = next((k for k, v in models.items() if v.get("kind") == "fast_lr" and not v.get("sigma")), None)
        fast_az = {(int(v["n"]), int(v["m"])): k for k, v in models.items()
                   if v.get("kind") == "fast_az" and not v.get("sigma")}
        sizes = sorted({(k[2], k[3]) for k in needed})
        for size, stochastic in sizes:
            for label, model in (("FastLR", fast_lr), ("FastAZ", fast_az.get(size))):
                if model is None:
                    continue
                inst = instances[representative[size]]
                policy = _policy_for("LR" if label == "FastLR" else "AZ", size, model, artifacts, backend)
                fit = time_per_iteration(inst, policy, depths, iterations, repeats, seed=seed,
                                         sigma=0.1 if stochastic else None)
                first = fit["a"] + fit["b"] * inst.n_ops
                timing_rows.append({"configuration": label, "network": family_of(model),
                                    "size": f"{size[0]}x{size[1]}", "stochastic": stochastic, "greedy": False,
                                    "instance": inst.name, "ms_per_iteration_first_decision": first * 1e3,
                                    "ms_per_iteration_mid_schedule": (fit["a"] + fit["b"] * inst.n_ops / 2) * 1e3,
                                    "a_seconds": fit["a"], "b_seconds_per_operation": fit["b"]})
                log(f"  {label:6s} {size[0]:2d}x{size[1]:<2d} {'stochastic' if stochastic else 'static    '} "
                    f"{first * 1e3:9.3f} ms per iteration at the first decision")
    timing = pd.DataFrame(timing_rows)

    def cost(runs: list[Planned]) -> float:
        return sum(run_seconds(p, coeff, EXPECTED_SIZE[p.instance][0] * EXPECTED_SIZE[p.instance][1])
                   for p in runs) / 3600.0

    # the design and its reductions (Section 3.6.3)
    subset = set(pcfg.get("large_subset", []))
    reduced = {k: list(v) for k, v in designs.items()}
    steps = [("full design", {k: list(v) for k, v in reduced.items()})]
    if pcfg.get("reductions", True):
        if "rq4" in reduced:
            reduced["rq4"] = [p for p in reduced["rq4"] if not (p.name == "LR" and p.calibration == (10, 10))]
            steps.append(("1. RQ4 with the 6x6 and 15x15 networks", {k: list(v) for k, v in reduced.items()}))
        if "rq3" in reduced:
            reduced["rq3"] = [p for p in reduced["rq3"] if p.name == "U" or p.level in (0.0, 0.5)]
            steps.append(("2. RQ3 with the entropy levels 0 and 0.5", {k: list(v) for k, v in reduced.items()}))

        def is_large(name: str) -> bool:
            n, m = EXPECTED_SIZE[name]
            return n * m > 250

        for key, runs in reduced.items():
            budgets = [p.budget_value for p in runs if p.name == "LR" and p.budget_kind == "iterations"]
            if budgets:
                largest = max(budgets)
                reduced[key] = [p for p in runs if not (p.name == "LR" and p.budget_kind == "iterations"
                                                        and p.budget_value == largest and is_large(p.instance)
                                                        and p.instance not in subset)]
        steps.append(("3. largest iteration budget of LR on a subset of the large instances",
                      {k: list(v) for k, v in reduced.items()}))

    workers = int(pcfg.get("workers", 1))
    available = float(pcfg.get("available_hours", 0) or 0)
    design_rows, detail_rows = [], []
    for label, state in steps:
        total = 0.0
        row = {"design": label}
        for key, runs in state.items():
            hours = cost(runs)
            row[f"{key}_core_hours"] = hours
            row[f"{key}_runs"] = len(runs)
            total += hours
        row["total_core_hours"] = total
        row["wall_hours"] = total / workers
        row["fits"] = (total / workers <= available) if available else None
        design_rows.append(row)
    for key, runs in designs.items():
        variants = list(dict.fromkeys(p.variant for p in runs))
        for variant in variants:
            sel = [p for p in runs if p.variant == variant]
            detail_rows.append({"experiment": key, "configuration": sel[0].name, "variant": variant,
                                "network": family_of(sel[0].model) or "-",
                                "levels": ", ".join(f"{v:g}" for v in sorted({p.level for p in sel})),
                                "runs": len(sel), "core_hours": cost(sel)})
    design = pd.DataFrame(design_rows)
    detail = pd.DataFrame(detail_rows)
    out = {"timing": timing, "design": design, "by_configuration": detail, "workers": workers,
           "available_hours": available}
    if pcfg.get("self_play_training", True):
        out["training"] = training_cost(cfg, coeff, instances, representative, artifacts, backend)
    if pcfg.get("table_instances") and pcfg.get("table_configurations"):
        log("time of one iteration at the first decision, at the levels of the experiments")
        out["iteration_table"] = iteration_table(cfg, artifacts, instances, pcfg, levels, backend, log)
        log("the same, every distribution sampled at level 0.5 (as in the first pilot study)")
        out["iteration_table_sampled"] = iteration_table(cfg, artifacts, instances, pcfg, levels, backend, log,
                                                         sampled=True)
    if pcfg.get("training_models"):
        out["self_labelling"] = time_self_labelling(cfg, list(pcfg["training_models"]), workers,
                                                    Path(cfg["paths"]["artifacts"]).parent / "artifacts_pilot",
                                                    log)
        if pcfg.get("training_plan"):
            out["training_plan"] = training_plan(out["self_labelling"], list(pcfg["training_plan"]))
    return out


def training_plan(timed: pd.DataFrame, names: list) -> pd.DataFrame:
    """Estimated minutes of every network to be trained, from the timed network of the same kind and size (a level
    of disturbance stands for the other: ``_s020`` is estimated from ``_s010``).  ``scratch/<name>``: trained from
    scratch (a network of AZ type copies its teacher first); ``<name>`` with a disturbance level: fine-tuned from its
    nominal twin (no teacher)."""
    rows = []
    if timed.empty:
        return pd.DataFrame()
    by_name = timed.set_index("model")
    for entry in names:
        scratch = str(entry).startswith("scratch/")
        name = str(entry).split("/")[-1]
        ref = name if name in by_name.index else name.replace("_s020", "_s010")
        if ref not in by_name.index:
            rows.append({"network": entry, "timed_as": None})
            continue
        r = by_name.loc[ref]
        teacher = float(r["seconds_teacher"] or 0.0)
        fine_tuned = "_s0" in name and not scratch
        fixed = float(r["seconds_setup"] or 0.0) + float(r["seconds_baselines"] or 0.0) + \
            (0.0 if fine_tuned else teacher) + float(r["seconds_start_validation"] or 0.0)
        per = float(r["seconds_per_iteration"])
        rows.append({"network": entry, "timed_as": ref, "start": "fine-tuned" if fine_tuned else
                     ("from scratch" if scratch else "nominal"),
                     "minutes_20_iterations": (fixed + 20 * per) / 60, "minutes_50_iterations": (fixed + 50 * per) / 60})
    table = pd.DataFrame(rows)
    if "minutes_20_iterations" in table.columns:
        estimated = table["minutes_20_iterations"].notna()
        total = table[["minutes_20_iterations", "minutes_50_iterations"]].sum()
        table = pd.concat([table, pd.DataFrame([{"network": "total", "timed_as": f"{int(estimated.sum())} of "
                                                 f"{len(table)} networks estimated",
                                                 "minutes_20_iterations": total.iloc[0],
                                                 "minutes_50_iterations": total.iloc[1]}])], ignore_index=True)
    return table


def iteration_table(cfg: dict, artifacts: Artifacts, instances: dict, pcfg: dict, levels: dict, backend: str,
                    log: Callable[[str], None] = print, sampled: bool = False) -> pd.DataFrame:
    """Time of one iteration at the first decision of each instance of ``pilot.table_instances`` (ms), for every
    distribution of ``pilot.table_configurations`` ({label, name, model (with {size}), level_key}), at the level
    chosen for it (greedy when that level is 0; ``sampled``: every distribution sampled at level 0.5, as in the
    first pilot study), and its ratio to U (Table 4.3)."""
    iterations, repeats, seed = int(pcfg.get("iterations", 30)), int(pcfg.get("repeats", 3)), int(cfg.get("seed", 0))
    models = cfg.get("models") or {}
    rows = []
    for inst_name in pcfg["table_instances"]:
        inst = instances[inst_name]
        size = (inst.n, inst.m)
        row = {"instance": inst_name, "size": f"{inst.n}x{inst.m}"}
        for spec in pcfg["table_configurations"]:
            label, name = spec["label"], spec["name"]
            model = spec.get("model")
            if model:
                model = model.format(size=f"{inst.n}x{inst.m}")
                if model not in models and not artifacts.has_model(model):
                    row[label] = np.nan                    # no network of this size (AZ-type networks)
                    continue
            level = 1.0 if name == "U" else float(levels.get(spec.get("level_key", name), 0.5))
            policy = _policy_for(name, size, model, artifacts, backend, greedy=level <= 0.0 and not sampled)
            fit = time_per_iteration(inst, policy, (0.0,), iterations, repeats, seed=seed)
            row[label] = fit["points"][0][1] * 1e3
            log(f"  {inst_name:6s} {label:8s} {row[label]:9.3f} ms per iteration at the first decision")
        if "U" in row and row["U"] == row["U"]:
            for spec in pcfg["table_configurations"]:
                label = spec["label"]
                if label != "U" and row.get(label) == row.get(label):
                    row[f"{label}/U"] = row[label] / row["U"]
        rows.append(row)
    return pd.DataFrame(rows)


def time_self_labelling(cfg: dict, names: list, workers: int, scratch: Path,
                        log: Callable[[str], None] = print) -> pd.DataFrame:
    """One iteration of self-labelling of every network in ``names``, timed with ``workers`` in ``scratch`` (removed
    afterwards).  A network that copies a teacher copies an untrained network of the teacher's architecture (the cost
    does not depend on the weights); a network for disturbances is validated in the fixed scenarios.  The estimate
    of the whole training adds the setup, the references under disturbances, the copy of the teacher, one
    validation of the start network (networks that start from another one) and 20 or 50 iterations."""
    from ..cli import _train_config
    from ..training.self_label import SIZE_FREE, SelfLabelTrainer

    rows = []
    models = cfg.get("models") or {}
    root = scratch / "models"
    for name in names:
        if name not in models:
            log(f"  [{name}] not listed under 'models', skipped")
            continue
        shutil.rmtree(scratch, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        tc = _train_config(cfg, name, workers)
        tc.self_label = {**(tc.self_label or {}), "iterations": 1, "patience": None, "min_iterations": 0,
                         "init": None}
        tc.verbose = 0
        tc.reference_models = str(root)
        spec = models[name]
        teacher = None
        if spec["kind"] not in SIZE_FREE:                 # AZ-type: the teacher of its kind or its own ('copies')
            by_kind = (tc.self_label or {}).get("teacher")
            teacher = spec.get("copies") or (by_kind.get(spec["kind"]) if isinstance(by_kind, dict) else by_kind)
        if teacher:
            tname = f"{teacher}_{spec['n']}x{spec['m']}"
            tspec = model_spec(cfg, tname)
            kind = tspec.get("kind", "gin")
            hparams = {**dict(get(cfg, f"training.networks.{kind}", {}) or {}), **dict(tspec.get("hparams") or {})}
            if kind in ("ffnn", "fast_az"):
                hparams.update(n=spec["n"], m=spec["m"])
            save_checkpoint(root / tname / "best.pt", build_model(kind, hparams), {"method": "self_label"})
        t0 = time.perf_counter()
        trainer = SelfLabelTrainer(tc, root / name, log=lambda *_: None)
        summary = trainer.run()
        wall = time.perf_counter() - t0
        timing = summary.get("timing", {})
        hist = trainer.history[-1] if trainer.history else {}
        per_iteration = float(timing.get("seconds_per_iteration", np.nan))
        # every network but the smallest of a size-free family starts from another network (a smaller size, its
        # nominal twin or the copied teacher), whose validation is part of its training
        starts_from_other = not (spec["kind"] in SIZE_FREE and int(spec["n"]) * int(spec["m"]) <= 36)
        start = float(timing.get("seconds_start") or 0.0)
        if not start and starts_from_other:
            start = float(hist.get("seconds_validate", 0.0))
        fixed = float(timing.get("seconds_setup", 0.0)) + float(timing.get("seconds_baselines", 0.0)) + \
            float(timing.get("seconds_teacher", 0.0)) + start
        rows.append({"model": name, "kind": spec["kind"], "size": f"{spec['n']}x{spec['m']}",
                     "sigma": spec.get("sigma"), "teacher": teacher, "workers": workers,
                     "seconds_setup": timing.get("seconds_setup"), "seconds_baselines": timing.get("seconds_baselines"),
                     "seconds_teacher": timing.get("seconds_teacher"), "seconds_start_validation": start,
                     "seconds_per_iteration": per_iteration, "seconds_sample": hist.get("seconds_sample"),
                     "seconds_fit": hist.get("seconds_fit"), "seconds_validate": hist.get("seconds_validate"),
                     "minutes_20_iterations": (fixed + 20 * per_iteration) / 60,
                     "minutes_50_iterations": (fixed + 50 * per_iteration) / 60,
                     "seconds_measured": wall})
        log(f"  [{name}] one iteration {per_iteration:.1f} s (sample {hist.get('seconds_sample', 0):.1f}, fit "
            f"{hist.get('seconds_fit', 0):.1f}, validate {hist.get('seconds_validate', 0):.1f}); teacher "
            f"{timing.get('seconds_teacher', 0):.1f} s -> about {(fixed + 20 * per_iteration) / 60:.1f} to "
            f"{(fixed + 50 * per_iteration) / 60:.1f} min")
    shutil.rmtree(scratch, ignore_errors=True)
    return pd.DataFrame(rows)


def training_cost(cfg: dict, coeff: dict, instances: dict, representative: dict, artifacts: Artifacts,
                  backend: str) -> pd.DataFrame:
    """Hours per generation of self-play for every network (one process)."""
    from ..mcts.puct import PUCTSearch

    tcfg = cfg.get("training", {})
    episodes = int(tcfg.get("episodes_per_generation", 40))
    iterations = int(tcfg.get("iterations", 100))
    rows = []
    for name, spec in (cfg.get("models") or {}).items():
        n, m = int(spec["n"]), int(spec["m"])
        size = (n, m)
        n_ops = n * m
        inst = instances.get(representative.get(size, ""))
        if inst is None:
            continue
        key = ("U", None, size, bool(spec.get("sigma")), False)
        if key not in coeff:
            fit = time_per_iteration(inst, UniformRollout(), iterations=20, repeats=2,
                                     sigma=spec.get("sigma"))
            coeff[key] = (fit["a"], fit["b"])
        a, b = coeff[key]
        gen0 = episodes * iterations * float((a + b * np.arange(n_ops, 0, -1)).sum()) / 3600.0
        hparams = {**dict(get(cfg, f"training.networks.{spec['kind']}", {}) or {}), **dict(spec.get("hparams") or {})}
        if spec["kind"] in ("ffnn", "fast_az"):
            hparams.update(n=n, m=m)
        infer = make_inference(build_model(spec["kind"], hparams), backend)
        state = _state_at_depth(inst, 0.5, 0)
        search = PUCTSearch(infer, lambda st: 0.0, seed=0)   # PUCT self-play for every network
        search.start(state)
        t0 = time.perf_counter()
        search.run_iterations(state, 50)
        per_iteration = (time.perf_counter() - t0) / 50
        later = episodes * iterations * n_ops * per_iteration / 3600.0
        rows.append({"model": name, "kind": spec["kind"], "size": f"{n}x{m}", "sigma": spec.get("sigma"),
                     "hours_generation_0": gen0, "hours_per_later_generation": later,
                     "ms_per_puct_iteration": per_iteration * 1e3})
    return pd.DataFrame(rows)

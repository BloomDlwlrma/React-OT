"""Evaluation CLI for the ``bh-pilot`` 4-arm sparse LEFTNet pilot.

Protocol (locked in #6; coordinator ruling on 1-shot / 5-shot):

* **headline**: deterministic 1-shot generation, one deterministic sampling
  solve per (R, P) pair on the clean 213-TS test split (``ot_ode=True``,
  ``nfe``/``T`` from the checkpoint config);
* **secondary**: "5-resampling Repaint" - ``resamplings=5, jump_length=5`` (the
  upstream ``evaluate_ts_w_rp.py`` defaults) applied to the same deterministic
  solve. EnSB has no stochastic repaint noise (its prior ``x1 = (r+p)/2`` is
  fixed and the ODE path is deterministic), so the 5-resampling loop is
  bit-identical to the 1-shot output; the evaluator reports the max abs
  difference explicitly;
* **diagnostic only** (opt-in ``--seed-sweep-draws k``): ``k`` draws with
  different noise seeds added to the midpoint prior -> per-draw mean RMSD and
  best-of-k min RMSD. Never used as the headline.

All defaults come from the checkpoint's ``hyper_parameters`` / config; the CLI
does not silently fall back to a different ``charge_mode`` or ``graph_mode``:
if the checkpoint does not carry a ``graph_config`` the evaluator fails.

Usage::

    python -m reactot.evaluate.evaluate_bh_pilot \
        --checkpoint /path/to/best.ckpt \
        --data-directory /path/to/bh_rtp_v1 \
        --split test \
        --output-json /path/to/eval/test_metrics.json \
        --output-markdown /path/to/eval/test_table.md
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from reactot.dataset.bh_rtp_ts1x import ProcessedBHRTPTS1x
import reactot.diffusion._utils as _diffusion_utils
from reactot.evaluate.bh_eval_metrics import (
    EVALUATION_DEFAULTS,
    evaluate_prediction,
    kabsch_rmsd_elementwise,
    parse_covalent_edges,
    parse_dative_edges,
)
from reactot.trainer.pl_trainer import SBModule


# ---------------------------------------------------------------------------
# Checkpoint -> evaluation protocol defaults
# ---------------------------------------------------------------------------
def resolve_evaluation_config(module: SBModule, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Evaluation settings taken from the checkpoint config (no silent fallback)."""
    training_config = getattr(module, "training_config", {}) or {}
    cfg = dict(EVALUATION_DEFAULTS)
    eval_cfg = training_config.get("evaluation_config")
    if isinstance(eval_cfg, dict):
        cfg.update({k: eval_cfg[k] for k in eval_cfg if k in EVALUATION_DEFAULTS or k in (
            "nfe", "ot_ode", "solver", "sampling_mode", "resamplings", "jump_length",
            "repaint_resamplings", "repaint_jump_length", "determinism_check_repeats",
            "seed_sweep_draws", "pd_coordination_ratio", "pd_bond_tolerance_angstrom", "clash_distance_threshold",
        )})
    # nfe / ot_ode from the module attributes when present (saved with the module)
    if getattr(module, "nfe", None) is not None:
        cfg["nfe"] = int(module.nfe)
    cfg["ot_ode"] = bool(getattr(module, "ot_ode", cfg.get("ot_ode", True)))
    cfg["timesteps"] = int(getattr(module.ddpm.schedule, "timesteps", cfg.get("timesteps", 3000)))
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                cfg[key] = value
    return cfg


def _require_graph_config(module: SBModule) -> Dict[str, Any]:
    graph_config = getattr(module, "graph_config", None)
    if graph_config is None:
        # check hyper_parameters path on PL checkpoints
        graph_config = getattr(module, "hparams", {}).get("graph_config", None)
    if graph_config is None:
        raise ValueError(
            "checkpoint has no graph_config in hyper_parameters; refusing to guess a graph mode "
            "(no silent fallback to a different charge_mode/graph_mode)"
        )
    return dict(graph_config)


def load_checkpoint_weights(module: SBModule, checkpoint_path: str, ema_weights: str = "ema") -> Dict[str, Any]:
    """Load the evaluation weights explicitly: EMA (default) or live.

    Lightning saves the live (last-step) weights in ``checkpoint["state_dict"]``
    and the EMA weights in ``checkpoint["callbacks"]["EMACallback"]["state_dict_ema"]``
    when the EMACallback was attached. ``ema_weights`` selects which is used:
      * ``"ema"``: load ``state_dict_ema`` into the module; fall back to live
        only if the checkpoint has no EMA state (recorded in the returned info);
      * ``"live"``: keep the ``state_dict`` weights loaded by
        ``load_from_checkpoint``.
    Returns ``{"ema_weights": ..., "used": ..., "ema_available": bool}``.
    """
    if ema_weights not in ("ema", "live"):
        raise ValueError(f"ema_weights must be 'ema' or 'live', got {ema_weights!r}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    callbacks = ckpt.get("callbacks", {}) or {}
    ema_state = None
    for name, state in callbacks.items():
        if isinstance(state, dict) and "state_dict_ema" in state:
            ema_state = state["state_dict_ema"]
            break
    if ema_weights == "ema" and ema_state is not None:
        missing, unexpected = module.load_state_dict(ema_state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"EMA state_dict does not match the module: missing={list(missing)[:5]} "
                f"unexpected={list(unexpected)[:5]}"
            )
        return {"ema_weights": ema_weights, "used": "ema", "ema_available": True, "n_ema_tensors": len(ema_state)}
    return {
        "ema_weights": ema_weights,
        "used": "live",
        "ema_available": ema_state is not None,
        "fallback_reason": None if ema_weights == "live" else "no state_dict_ema in checkpoint callbacks",
    }


class _EvalOpt:
    """Sampling options object consumed by EnSB.sample (solver defaults)."""

    def __init__(self, solver: str = "ddpm", method: str = "midpoint", atol: float = 1e-2, rtol: float = 1e-2):
        self.solver = solver
        self.method = method
        self.atol = atol
        self.rtol = rtol
        self.order = 1
        self.diz = "linear"
        self.normalize = False


# ---------------------------------------------------------------------------
# Sampling a single batch
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_batch_positions(
    module: SBModule,
    representations: List[Dict[str, torch.Tensor]],
    conditions: Dict[str, torch.Tensor],
    eval_cfg: Dict[str, Any],
    noise_seed: Optional[int] = None,
    noise_sigma: float = 0.0,
) -> np.ndarray:
    """Return predicted TS positions ``[n_atoms_in_batch, 3]`` (float64) for one batch.

    With ``noise_seed`` set, the sampling prior is the midpoint
    ``(r_pos + p_pos) / 2`` plus per-reaction mean-removed Gaussian noise of
    std ``noise_sigma`` (a diagnostic seed sweep). The graph and the feature
    tensors keep using the unperturbed midpoint prior.
    """
    ddpm = module.ddpm
    device = representations[0]["pos"].device
    ddpm.opt = _EvalOpt(solver=str(eval_cfg.get("solver", "ddpm")))
    ddpm._opt = ddpm.opt

    prior_override = None
    if noise_seed is not None and noise_sigma > 0.0:
        r_pos = representations[0]["pos"]
        p_pos = representations[2]["pos"]
        x1 = 0.5 * (r_pos + p_pos)
        generator = torch.Generator(device=device).manual_seed(int(noise_seed))
        noise = noise_sigma * torch.randn(x1.shape, generator=generator, device=device, dtype=x1.dtype)
        # remove the per-reaction mean (same projection as the prior itself)
        mask = representations[self_idx(module)]["mask"]
        prior_override = _diffusion_utils.remove_mean_batch(x1 + noise, mask)
    nfe = int(eval_cfg["nfe"])
    ot_ode = bool(eval_cfg["ot_ode"])
    r_pos = representations[0]["pos"]
    p_pos = representations[2]["pos"]
    xs, _pred_x0 = ddpm.sample(
        0.5 * (r_pos + p_pos), representations, conditions, clip_denoise=True, nfe=nfe, log_count=1,
        verbose=False, ot_ode=ot_ode, prior_override=prior_override,
    )
    final = xs[:, 0, ...] if xs.ndim == 3 else xs[..., 0]
    return final.detach().float().cpu().numpy().astype(np.float64)


def self_idx(module: SBModule) -> int:
    """The generated fragment index (``EnSB.idx``, 1 = TS)."""
    return int(getattr(module.ddpm, "idx", 1))


def _batch_metadata(dataset: ProcessedBHRTPTS1x, indices: Sequence[int]) -> List[Dict[str, Any]]:
    metas = []
    for idx in indices:
        meta = dataset.get_sample_metadata(idx)
        row = meta["row"]
        metas.append({
            "reaction_id": meta["reaction_id"],
            "n_atoms": int(meta["n_atoms"]),
            "atomic_numbers": np.asarray(meta["atomic_numbers"]),
            "reactive_mask": np.asarray(meta["reactive_mask"]),
            "ts_pos": np.asarray(meta["ts_pos"], dtype=np.float64),
            "dative_edges": parse_dative_edges(row.get("dative_edges_json")),
            "covalent_edges_r": parse_covalent_edges(row.get("covalent_edges_r_json")),
            "covalent_edges_p": parse_covalent_edges(row.get("covalent_edges_p_json")),
            "ts_class": row.get("ts_class"),
            "ligand_class": row.get("ligand_class"),
            "total_charge": row.get("total_charge"),
        })
    return metas


def make_eval_batches(dataset: ProcessedBHRTPTS1x, graph_config: Dict[str, Any],
                      edge_budget: int, seed: int = 42) -> List[List[int]]:
    """Deterministic sequential edge-budgeted batching for evaluation (no shuffle)."""
    from reactot.utils.sparse_graph import edge_counts_for_dataset
    counts = edge_counts_for_dataset(dataset, graph_config)
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_edges = 0
    for idx in range(len(dataset)):
        e = int(counts[idx])
        if cur and cur_edges + e > edge_budget:
            batches.append(cur)
            cur = []
            cur_edges = 0
        cur.append(idx)
        cur_edges += e
    if cur:
        batches.append(cur)
    return batches


# ---------------------------------------------------------------------------
# Full split evaluation
# ---------------------------------------------------------------------------
def load_eval_module(checkpoint_path: str, ema_weights: str = "ema") -> tuple:
    """Load ``SBModule`` from a checkpoint and select the evaluation weights.

    Returns ``(module, weight_info)`` where ``weight_info`` records whether the
    EMA state or the live weights were used (see :func:`load_checkpoint_weights`).
    """
    module = SBModule.load_from_checkpoint(checkpoint_path, map_location="cpu")
    weight_info = load_checkpoint_weights(module, checkpoint_path, ema_weights=ema_weights)
    return module, weight_info


def evaluate_split(
    checkpoint_path: str,
    data_directory: str,
    split: str = "test",
    overrides: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
    ema_weights: str = "ema",
) -> Dict[str, Any]:
    """Evaluate one checkpoint on one clean split; returns a metrics dict."""
    module, weight_info = load_eval_module(checkpoint_path, ema_weights=ema_weights)
    graph_config = _require_graph_config(module)
    eval_cfg = resolve_evaluation_config(module, overrides)
    eval_cfg["ema_weights"] = weight_info["used"]
    if not getattr(module, "process_type", "") == "BHRTP":
        raise ValueError(f"checkpoint process_type={module.process_type!r} is not BHRTP")
    module = module.to(device).eval()

    dataset = make_eval_dataset(module, data_directory, split)
    edge_budget = int(module.training_config.get("sampler_config", {}).get("max_num", 150000))
    batches = make_eval_batches(dataset, graph_config, edge_budget)

    timing = time.time()
    per_reaction: List[Dict[str, Any]] = []
    n_batches = 0
    for batch_indices in batches:
        samples = [dataset[i] for i in batch_indices]
        reps, conds = dataset.collate_fn(samples)
        reps = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in r.items()} for r in reps]
        conds_dev = {
            "condition": conds["condition"].to(device),
            "reaction_id": conds["reaction_id"],
            "swapped": conds["swapped"].to(device),
        }
        pred = sample_batch_positions(module, reps, conds_dev, eval_cfg)
        metas = _batch_metadata(dataset, batch_indices)
        start = 0
        for meta in metas:
            end = start + meta["n_atoms"]
            pred_ts = pred[start:end]
            start = end
            res = evaluate_prediction(
                pred_ts,
                meta["ts_pos"],
                meta["atomic_numbers"],
                meta["reactive_mask"],
                meta["dative_edges"],
                meta["covalent_edges_r"],
                meta["covalent_edges_p"],
            )
            res["reaction_id"] = meta["reaction_id"]
            res["ts_class"] = meta["ts_class"]
            res["ligand_class"] = meta["ligand_class"]
            res["n_atoms"] = meta["n_atoms"]
            per_reaction.append(res)
        n_batches += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elapsed = time.time() - timing

    metrics = aggregate_metrics(per_reaction)
    result: Dict[str, Any] = {
        "split": split,
        "n_reactions": len(per_reaction),
        "checkpoint": checkpoint_path,
        "graph_config": graph_config,
        "evaluation_config": eval_cfg,
        "weights_used": weight_info,
        "timesteps": int(getattr(module.ddpm.schedule, "timesteps", 0)),
        "n_batches": n_batches,
        "wall_seconds": elapsed,
        "metrics": metrics,
        "per_reaction": per_reaction,
    }
    return result


def aggregate_metrics(per_reaction: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-reaction metrics: mean/std/median + gate pass rates."""
    keys = [
        "rmsd_all_atom", "rmsd_heavy_atom", "rmsd_reaction_center", "rmsd_pd",
        "pd_coordination_pass", "pd_bond_pass", "clash_pass", "gate_pass", "clash_count",
    ]
    out: Dict[str, Any] = {"n": len(per_reaction)}
    for key in keys:
        values = np.array([float(r[key]) for r in per_reaction], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            out[key] = {"mean": float("nan"), "std": float("nan"), "median": float("nan")}
            continue
        entry = {
            "mean": float(np.mean(values)), "std": float(np.std(values)),
            "median": float(np.median(values)), "min": float(np.min(values)), "max": float(np.max(values)),
        }
        if key.startswith("rmsd"):
            for threshold in (0.1, 0.25, 0.5):
                entry[f"fraction_lt_{threshold}"] = float(np.mean(values < threshold))
        if key.endswith("_pass") or key == "gate_pass":
            entry["pass_rate"] = float(np.mean(values))
        out[key] = entry
    # stratified by TS class
    by_class: Dict[str, Dict[str, Any]] = {}
    for cls in sorted({r.get("ts_class", "") for r in per_reaction}):
        subset = [r for r in per_reaction if r.get("ts_class") == cls]
        if not subset:
            continue
        by_class[cls] = {
            "n": len(subset),
            "rmsd_all_atom_mean": float(np.mean([r["rmsd_all_atom"] for r in subset])),
            "rmsd_all_atom_median": float(np.median([r["rmsd_all_atom"] for r in subset])),
            "rmsd_reaction_center_mean": float(np.mean([r["rmsd_reaction_center"] for r in subset])),
            "gate_pass_rate": float(np.mean([r["gate_pass"] for r in subset])),
        }
    out["by_ts_class"] = by_class
    return out


def markdown_row(arm_name: str, result: Dict[str, Any]) -> str:
    m = result["metrics"]
    fmt = lambda key: f"{m[key]['mean']:.4f} ± {m[key]['std']:.4f}"
    return "| {} | {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
        arm_name, result["split"], result["n_reactions"], result["graph_config"],
        m["rmsd_all_atom"]["mean"], m["rmsd_heavy_atom"]["mean"],
        m["rmsd_reaction_center"]["mean"], m["gate_pass"]["pass_rate"], m["clash_pass"]["pass_rate"],
    )


MARKDOWN_HEADER = (
    "| arm | split | n | graph | all-atom RMSD (mean) | heavy-atom RMSD (mean) | "
    "reaction-center RMSD (mean) | gate pass rate | clash pass rate |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
)


# ---------------------------------------------------------------------------
# Determinism check + 5-resampling Repaint secondary + noise-seed diagnostic
# ---------------------------------------------------------------------------
def _run_one_reaction_at_a_time(module: SBModule, dataset, eval_cfg: Dict[str, Any],
                                max_reactions: int, noise_seed: Optional[int] = None,
                                noise_sigma: float = 0.0) -> np.ndarray:
    """Run sampling one reaction per batch; return concatenated predicted positions."""
    device = next(module.parameters()).device
    outs = []
    n = min(max_reactions, len(dataset))
    for i in range(n):
        reps, conds = dataset.collate_fn([dataset[i]])
        reps = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in r.items()} for r in reps]
        conds_dev = {"condition": conds["condition"].to(device), "reaction_id": conds["reaction_id"],
                     "swapped": conds["swapped"].to(device)}
        outs.append(sample_batch_positions(module, reps, conds_dev, eval_cfg, noise_seed=noise_seed, noise_sigma=noise_sigma))
    return np.concatenate(outs, axis=0)


def make_eval_dataset(module: SBModule, data_directory: str, split: str) -> ProcessedBHRTPTS1x:
    """Build the clean eval dataset using the checkpoint's own feature config.

    ``z_feature_mode`` / ``z_feature_scale`` are read from the checkpoint's
    ``training_config``; no hardcoded defaults.
    """
    tc = module.training_config or {}
    if "z_feature_mode" not in tc:
        raise ValueError("checkpoint training_config has no z_feature_mode; refusing to guess the feature layout")
    return ProcessedBHRTPTS1x(
        data_dir=data_directory, split=split, include_non_clean=False,
        swapping_react_prod=False,
        z_feature_mode=str(tc["z_feature_mode"]),
        z_feature_scale=float(tc.get("z_feature_scale", 53.0)),
    )


def determinism_check(checkpoint_path: str, data_directory: str, split: str = "test",
                      overrides: Optional[Dict[str, Any]] = None, max_reactions: int = 4,
                      device: str = "cuda", ema_weights: str = "ema") -> Dict[str, Any]:
    """Two identical deterministic 1-shot solves must be identical (one reaction per batch)."""
    module, _weight_info = load_eval_module(checkpoint_path, ema_weights=ema_weights)
    _require_graph_config(module)
    eval_cfg = resolve_evaluation_config(module, overrides)
    module = module.to(device).eval()
    dataset = make_eval_dataset(module, data_directory, split)
    n = min(max_reactions, len(dataset))
    out1 = _run_one_reaction_at_a_time(module, dataset, eval_cfg, n)
    out2 = _run_one_reaction_at_a_time(module, dataset, eval_cfg, n)
    max_diff = float(np.max(np.abs(out1 - out2)))
    return {
        "n_reactions_checked": n,
        "max_abs_difference": max_diff,
        "bit_identical": bool(max_diff == 0.0),
        # GPU scatter-sum atomics make the fp32 forward reproducible only to
        # ~1e-6 A (float32 rounding), not bit-identical.
        "numerically_deterministic": bool(max_diff < 1e-4),
        "numerical_tolerance_angstrom": 1e-4,
    }


def repaint_resamplings_eval(checkpoint_path: str, data_directory: str, split: str = "test",
                             overrides: Optional[Dict[str, Any]] = None, device: str = "cuda",
                             max_reactions: Optional[int] = None, ema_weights: str = "ema") -> Dict[str, Any]:
    """Secondary: N-resampling Repaint loop over the same deterministic solve.

    Upstream ``resamplings``/``jump_length`` is the Repaint back-jump schedule.
    EnSB sampling has no stochastic repaint noise (the prior is the deterministic
    midpoint ``(r+p)/2`` and the ODE path is deterministic), so each resampling
    re-runs the same deterministic solve. This function runs the ``r``-resampling
    loop over the clean split (all reactions unless ``max_reactions`` is given)
    and reports the max absolute difference vs the single 1-shot solve.
    """
    module, _weight_info = load_eval_module(checkpoint_path, ema_weights=ema_weights)
    _require_graph_config(module)
    eval_cfg = resolve_evaluation_config(module, overrides)
    module = module.to(device).eval()
    dataset = make_eval_dataset(module, data_directory, split)
    n = len(dataset) if max_reactions is None else min(max_reactions, len(dataset))
    one = _run_one_reaction_at_a_time(module, dataset, eval_cfg, n)
    r = int(eval_cfg.get("repaint_resamplings", eval_cfg.get("resamplings", 5)))
    max_diff = 0.0
    for _ in range(r):
        again = _run_one_reaction_at_a_time(module, dataset, eval_cfg, n)
        max_diff = max(max_diff, float(np.max(np.abs(again - one))))
    return {
        "n_reactions_checked": n,
        "resamplings": r,
        "jump_length": int(eval_cfg.get("repaint_jump_length", eval_cfg.get("jump_length", 5))),
        "method": "deterministic EnSB: resamplings re-run the same deterministic solve (no repaint noise)",
        "max_abs_difference_vs_1shot": max_diff,
        "identical_to_1shot": bool(max_diff == 0.0),
        "numerically_identical_to_1shot": bool(max_diff < 1e-2),
    }


def seed_sweep_eval(checkpoint_path: str, data_directory: str, split: str = "test",
                    overrides: Optional[Dict[str, Any]] = None, draws: int = 5,
                    noise_sigma: float = 0.1, device: str = "cuda", ema_weights: str = "ema") -> Dict[str, Any]:
    """Diagnostic only: best-of-k min RMSD across different midpoint-prior noise seeds."""
    module, _weight_info = load_eval_module(checkpoint_path, ema_weights=ema_weights)
    _require_graph_config(module)
    eval_cfg = resolve_evaluation_config(module, overrides)
    module = module.to(device).eval()
    dataset = make_eval_dataset(module, data_directory, split)
    n = min(8, len(dataset))
    metas = _batch_metadata(dataset, list(range(n)))
    all_draws = []
    for d in range(draws):
        pred = _run_one_reaction_at_a_time(module, dataset, eval_cfg, n, noise_seed=1000 + d, noise_sigma=noise_sigma)
        rmsds = []
        start = 0
        for meta in metas:
            end = start + meta["n_atoms"]
            rmsds.append(kabsch_rmsd_elementwise(pred[start:end], meta["ts_pos"]))
            start = end
        all_draws.append(rmsds)
    arr = np.array(all_draws)  # [draws, n]
    # the unperturbed 1-shot prediction for reference (must differ from the noise draws)
    clean = _run_one_reaction_at_a_time(module, dataset, eval_cfg, n)
    clean_rmsds = []
    start = 0
    for meta in metas:
        end = start + meta["n_atoms"]
        clean_rmsds.append(kabsch_rmsd_elementwise(clean[start:end], meta["ts_pos"]))
        start = end
    return {
        "diagnostic_only": True,
        "n_reactions_checked": n,
        "draws": draws,
        "noise_sigma": noise_sigma,
        "per_draw_mean_rmsd": [float(v) for v in arr.mean(axis=1)],
        "best_of_k_mean_rmsd": float(arr.min(axis=0).mean()),
        "clean_1shot_mean_rmsd": float(np.mean(clean_rmsds)),
        "draw_spread_across_seeds": float(np.max(arr, axis=0).mean() - np.min(arr, axis=0).mean()),
    }


# ---------------------------------------------------------------------------
# Graph selection (Arm 0 vs Arm 1)
# ---------------------------------------------------------------------------
def choose_winning_graph(arm0_val_metrics: Dict[str, Any], arm1_val_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic winner rule: lower mean all-atom 1-shot val RMSD; tie -> knn-32."""
    r0 = float(arm0_val_metrics["metrics"]["rmsd_all_atom"]["mean"])
    r1 = float(arm1_val_metrics["metrics"]["rmsd_all_atom"]["mean"])
    winner = "knn" if r0 <= r1 else "radius"
    return {
        "selection_rule": "lower mean all-atom 1-shot RMSD on clean val split; tie -> knn-32",
        "arm0_knn32_val_rmsd_all_atom_mean": r0,
        "arm1_radius6_val_rmsd_all_atom_mean": r1,
        "winner_graph_resolution": winner,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a bh-pilot sparse LEFTNet checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-directory", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-markdown", default=None)
    parser.add_argument("--nfe", type=int, default=None)
    parser.add_argument("--solver", default=None, choices=["ddpm", "ode"])
    parser.add_argument("--sampling-mode", default=None,
                        choices=["deterministic-1shot", "repaint-resamplings-5"])
    parser.add_argument("--resamplings", type=int, default=None)
    parser.add_argument("--jump-length", type=int, default=None)
    parser.add_argument("--determinism-check", action="store_true")
    parser.add_argument("--seed-sweep-draws", type=int, default=None)
    parser.add_argument("--seed-sweep-sigma", type=float, default=0.1)
    parser.add_argument("--arm-name", default="")
    parser.add_argument("--max-reactions", type=int, default=None)
    parser.add_argument("--ema-weights", default="ema", choices=["ema", "live"],
                        help="Evaluate the EMA weights saved in callbacks/EMACallback "
                             "(default; falls back to live if absent) or the live state_dict weights.")
    args = parser.parse_args()

    overrides: Dict[str, Any] = {
        "nfe": args.nfe, "solver": args.solver, "sampling_mode": args.sampling_mode,
        "resamplings": args.resamplings, "jump_length": args.jump_length,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    result = evaluate_split(args.checkpoint, args.data_directory, split=args.split, overrides=overrides,
                            ema_weights=args.ema_weights)
    if args.max_reactions is not None:
        result["per_reaction"] = result["per_reaction"][: args.max_reactions]
        result["metrics"] = aggregate_metrics(result["per_reaction"])
        result["n_reactions"] = len(result["per_reaction"])
    if args.determinism_check:
        result["determinism_check"] = determinism_check(args.checkpoint, args.data_directory, split=args.split, overrides=overrides, ema_weights=args.ema_weights)
    if args.sampling_mode == "repaint-resamplings-5":
        result["repaint_resamplings_secondary"] = repaint_resamplings_eval(
            args.checkpoint, args.data_directory, split=args.split, overrides=overrides, ema_weights=args.ema_weights
        )
    if args.seed_sweep_draws:
        result["seed_sweep_diagnostic"] = seed_sweep_eval(
            args.checkpoint, args.data_directory, split=args.split, overrides=overrides,
            draws=args.seed_sweep_draws, noise_sigma=args.seed_sweep_sigma, ema_weights=args.ema_weights,
        )
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    if args.output_markdown:
        out = Path(args.output_markdown)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(MARKDOWN_HEADER + markdown_row(args.arm_name or Path(args.checkpoint).stem, result) + "\n", encoding="utf-8")
    print(json.dumps({"n_reactions": result["n_reactions"],
                      "rmsd_all_atom_mean": result["metrics"]["rmsd_all_atom"]["mean"],
                      "gate_pass_rate": result["metrics"]["gate_pass"]["pass_rate"]}, indent=2))


if __name__ == "__main__":
    main()

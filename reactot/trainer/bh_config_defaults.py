"""Single source of defaults for the 4-arm ``bh-pilot`` sparse LEFTNet experiment.

Everything a config file can override lives here with a full-word name; the
arm configs under ``configs/bh_pilot_4arm/`` only override what differs per arm.
Full-word keys only (no abbreviations); every key has one canonical default.
"""

from __future__ import annotations

import copy
from typing import Any, Dict

# ---------------------------------------------------------------------------
# Model defaults (LEFTNet / EGNNDynamics)
# ---------------------------------------------------------------------------
MODEL_DEFAULTS: Dict[str, Any] = {
    "pos_require_grad": False,
    "cutoff": 10.0,
    "num_layers": 6,
    "hidden_channels": 196,
    "num_radial": 96,
    "in_hidden_channels": 8,
    "reflect_equiv": True,
    "legacy": True,
    "update": True,
    "pos_grad": False,
    "single_layer_output": True,
    "object_aware": True,
    "act_fn": "swish",
    "in_node_nf": 8,
    # Sparse LEFTNet extensions
    "radial_basis": "exponential",  # {"exponential", "linear_gaussian", "linear_bessel"}
    "radial_r_min": 0.8,
    "radial_r_max": 6.0,
    "frame_assembly": "fragment",  # {"assembled", "vectorized", "fragment"}
    # EquiMessage degree normalisation exponent (0.0 = upstream plain sum; 0.5 =
    # 1/sqrt(degree) scale needed for the pretrained backbone at bh-pilot sizes)
    "degree_normalization_exponent": 0.5,
}

# ---------------------------------------------------------------------------
# Graph defaults (reactot.utils.sparse_graph)
# ---------------------------------------------------------------------------
GRAPH_DEFAULTS: Dict[str, Any] = {
    "mode": "knn",  # {"knn", "radius"}
    "k": 32,
    "cutoff": 6.0,
}

# ---------------------------------------------------------------------------
# Optimizer / schedule defaults
# ---------------------------------------------------------------------------
OPTIMIZER_DEFAULTS: Dict[str, Any] = {
    "lr": 1e-4,
    "betas": [0.9, 0.999],
    "weight_decay": 0.0,
    "amsgrad": True,
}

# ---------------------------------------------------------------------------
# Training defaults
# ---------------------------------------------------------------------------
TRAINING_DEFAULTS: Dict[str, Any] = {
    "datadir": "",  # set from $BH_RTP_DIR at launch
    "split": "train",
    "condition_nf": 6,
    "remove_h": False,
    # Atomic-number feature: 12 one-hot + Z/z_feature_scale (no raw-Z spike)
    "z_feature_mode": "scaled",
    "z_feature_scale": 53.0,
    "bz": 4,  # per-step micro batch (dynamic sampler overrides)
    "num_workers": 0,
    "clip_grad": True,
    "gradient_clip_val": None,
    "ema": True,
    "ema_decay": 0.999,
    "swapping_react_prod": True,
    "reflection": False,
    "use_sampler": True,
    "sampler_config": {
        "max_num": 150000,
        "mode": "edge",
        "shuffle": True,
        "ddp": False,
        "drop_last": False,
        "max_batch": None,
    },
    # Effective batch size through gradient accumulation
    "effective_batch_size": 16,
    # Mixed precision
    "precision": "bf16-mixed",
    # Two-stage transfer schedule: Stage 1 = encoder warmup for the first
    # stage_one_epochs epochs; Stage 2 = full fine-tune for stage_two_epochs
    # epochs (the total epoch budget is min(max_epochs, stage_one + stage_two)).
    "stage_one_epochs": 15,
    "stage_two_epochs": 45,
    "max_epochs": 100,
    "encoder_learning_rate": 3e-4,
    "backbone_learning_rate": 5e-5,
    "train_input_projections_stage_one": True,
    "lr_schedule_type": None,
    "lr_schedule_config": {},
    # Validation cadence
    "validation_every_n_epochs": 1,
    "validation_sample_every_n_epochs": 5,
    "validation_sample_max_batches": 8,
    "validation_sample_max_reactions": 8,
    "validation_sample_nfe": 25,
    "early_stopping_patience": None,  # None -> patience = max_epochs (never fires)
    # Resumable chunking (Stage-1 policy: <= min(50 epochs, 12 h) per chunk)
    "chunk_max_epochs": 50,
    "chunk_max_seconds": 43200,
    "seed": 42,
}

# ---------------------------------------------------------------------------
# Evaluation defaults
# ---------------------------------------------------------------------------
EVALUATION_PROTOCOL_DEFAULTS: Dict[str, Any] = {
    "nfe": 25,
    "ot_ode": True,
    "solver": "ddpm",
    "sampling_mode": "deterministic-1shot",  # headline; secondary "repaint-resamplings-5"
    "resamplings": 1,
    "jump_length": 5,
    "repaint_resamplings": 5,
    "repaint_jump_length": 5,
    "determinism_check_repeats": 2,
    "use_permutation_search": False,
    "pd_coordination_ratio": 1.45,
    "pd_bond_tolerance_angstrom": 0.35,
    "clash_distance_threshold": 0.8,
    "seed_sweep_draws": 0,
}

# ---------------------------------------------------------------------------
# Arm registry
# ---------------------------------------------------------------------------
# Graph winner selection rule (deterministic, defined up front):
# compare Arm 0 (kNN-32) vs Arm 1 (6 A radius) on validation 1-shot RMSD
# (all-atom, mean over the clean val split, at the same epoch budget and
# identical settings); the lower mean all-atom RMSD wins; exact tie -> kNN-32.
GRAPH_SELECTION_RULE: Dict[str, Any] = {
    "metric": "val_rmsd_mean_all_atom",
    "selection_split": "val",
    "tie_break": "knn",
}

ARM_SPECS: Dict[str, Dict[str, Any]] = {
    "arm0_knn32_transfer": {
        "description": "kNN-32 aligned transfer anchor (embed_dim=6, pretrained exp(-r) RBF)",
        "graph": {"mode": "knn", "k": 32},
        "initialization": "pretrained_transfer",
        "embed_dim": 6,
        "radial_basis": "exponential",
        "radial_r_min": 0.8,
        "radial_r_max": 6.0,
        "stages": {"stage_one_epochs": 15, "stage_two_epochs": 45, "max_epochs": 60},
    },
    "arm1_radius6_transfer": {
        "description": "6 A radius aligned transfer (embed_dim=6, pretrained exp(-r) RBF)",
        "graph": {"mode": "radius", "cutoff": 6.0},
        "initialization": "pretrained_transfer",
        "embed_dim": 6,
        "radial_basis": "exponential",
        "radial_r_min": 0.8,
        "radial_r_max": 6.0,
        "stages": {"stage_one_epochs": 15, "stage_two_epochs": 45, "max_epochs": 60},
    },
    "arm2_widened_linear_rbf_transfer": {
        "description": "widened embed_dim=16 + linear Gaussian RBF [0.8, 6.0] A (num_rbf=96) transfer on winning graph",
        "graph": "WINNER",  # resolved by the selection rule
        "initialization": "pretrained_transfer",
        "embed_dim": 16,
        "radial_basis": "linear_gaussian",
        "radial_r_min": 0.8,
        "radial_r_max": 6.0,
        "stages": {"stage_one_epochs": 20, "stage_two_epochs": 100, "max_epochs": 120},
    },
    "arm3_scratch_leftnet": {
        "description": "random-init from-scratch LEFTNet control (embed_dim=16, linear Gaussian RBF) on winning graph",
        "graph": "WINNER",
        "initialization": "random",
        "embed_dim": 16,
        "radial_basis": "linear_gaussian",
        "radial_r_min": 0.8,
        "radial_r_max": 6.0,
        "stages": {"stage_one_epochs": 0, "stage_two_epochs": 120, "max_epochs": 120},
    },
}

DEFAULT_ARM_ORDER = [
    "arm0_knn32_transfer",
    "arm1_radius6_transfer",
    "arm2_widened_linear_rbf_transfer",
    "arm3_scratch_leftnet",
]


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def default_arm_config(arm_name: str, graph_resolution: str = "knn") -> Dict[str, Any]:
    """Full config dict for an arm with all defaults filled in.

    ``graph_resolution`` is ``"knn"`` or ``"radius"`` for arms whose graph is
    the ``WINNER`` of Arm 0 vs Arm 1.
    """
    spec = ARM_SPECS[arm_name]
    cfg: Dict[str, Any] = {
        "arm_name": arm_name,
        "description": spec["description"],
        "model_config": copy.deepcopy(MODEL_DEFAULTS),
        "graph_config": copy.deepcopy(GRAPH_DEFAULTS),
        "optimizer_config": copy.deepcopy(OPTIMIZER_DEFAULTS),
        "training_config": copy.deepcopy(TRAINING_DEFAULTS),
        "evaluation_config": copy.deepcopy(EVALUATION_PROTOCOL_DEFAULTS),
        "embed_dim": spec["embed_dim"],
        "initialization": spec["initialization"],
    }
    model_cfg = cfg["model_config"]
    model_cfg["radial_basis"] = spec["radial_basis"]
    model_cfg["radial_r_min"] = spec["radial_r_min"]
    model_cfg["radial_r_max"] = spec["radial_r_max"]
    # LEFTNet input width = embed_dim + condition_time(1) + condition_nf(6)
    in_hidden_channels = int(spec["embed_dim"]) + 1 + int(TRAINING_DEFAULTS.get("condition_nf", 6))
    model_cfg["in_hidden_channels"] = in_hidden_channels
    model_cfg["in_node_nf"] = in_hidden_channels
    cfg["in_hidden_channels"] = in_hidden_channels
    cfg["condition_nf"] = 6
    graph_spec = spec["graph"]
    if graph_spec == "WINNER":
        if graph_resolution == "knn":
            cfg["graph_config"] = {"mode": "knn", "k": 32, "cutoff": 6.0}
        elif graph_resolution == "radius":
            cfg["graph_config"] = {"mode": "radius", "k": 32, "cutoff": 6.0}
        else:
            raise ValueError(f"graph_resolution must be 'knn' or 'radius', got {graph_resolution!r}")
    else:
        cfg["graph_config"].update(graph_spec)
    cfg["training_config"].update(copy.deepcopy(spec["stages"]))
    return cfg

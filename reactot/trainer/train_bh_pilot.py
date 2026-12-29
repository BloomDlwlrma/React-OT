"""Training driver for the 4-arm ``bh-pilot`` sparse LEFTNet experiment.

Usage (from the repository root, with ``BH_RTP_DIR`` pointing at ``bh_rtp.v1``)::

    python -m reactot.trainer.train_bh_pilot \
        --config configs/bh_pilot_4arm/arm0_knn32_transfer.json \
        --output-directory /path/to/gitignored/run_dir \
        --pretrained-checkpoint reactot-pretrained.ckpt \
        [--graph-resolution knn|radius]   # for arms 2/3 (winning graph)
        [--pilot-epochs N]                 # optional short smoke run

Design notes
------------
* All config keys are full words; defaults live in
  :mod:`reactot.trainer.bh_config_defaults` (single source).
* Stage-1 encoder warmup freezes the ``LEFTNet`` backbone and trains only the
  vocabulary encoders (plus the widened input/output projections for the
  ``embed_dim=16`` arms); Stage-2 unfreezes everything with a smaller backbone
  learning rate. Stage boundaries live in the config.
* ``bf16`` mixed precision, gradient accumulation to ``effective_batch_size``
  (16), and the edge-budgeted ``DynamicBatchSampler`` (``mode="edge"``,
  ``E_max=150,000``) are configured from the config dict.
* Checkpoint/log output goes to ``--output-directory`` (external, gitignored);
  ``save_top_k`` keeps the best few checkpoints plus the last one, never
  ``save_top_k=-1``.
* The representative validation sample used for the periodic validation RMSD
  readout is cached and deterministic.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from reactot.model import LEFTNet
from reactot.model.checkpoint_surgery import (
    build_transfer_source,
    count_module_parameters,
    load_pretrained_states,
    summarize_transfer,
)
from reactot.trainer.bh_config_defaults import (
    ARM_SPECS,
    GRAPH_SELECTION_RULE,
    default_arm_config,
    deep_merge,
)
from reactot.trainer.pl_trainer import SBModule


# ---------------------------------------------------------------------------
# Stage scheduler callback
# ---------------------------------------------------------------------------
class StageSchedulerCallback(Callback):
    """Switches between Stage-1 encoder warmup and Stage-2 full fine-tuning.

    Stage-1: freeze the LEFTNet backbone (everything in ``ddpm.dynamics.model``
    except the widened input projections when ``embed_dim`` differs from the
    pretrained one) and train only encoders (+ the new projections). Stage-2:
    unfreeze everything and set the backbone learning rate group.
    """

    def __init__(self, stage_one_epochs: int, log_every: int = 1):
        self.stage_one_epochs = int(stage_one_epochs)
        self.log_every = int(log_every)
        self._stage = None

    def _apply_stage(self, pl_module: SBModule, stage: int) -> None:
        if self._stage == stage:
            return
        self._stage = stage
        dynamics = pl_module.ddpm.dynamics
        backbone = dynamics.model
        optimizer = pl_module.optimizers() if hasattr(pl_module, "optimizers") else None
        train_cfg = pl_module.training_config
        if stage == 1:
            # Freeze the pretrained geometric backbone; keep encoders (+ new
            # widened input projection rows if any) trainable.
            for name, param in backbone.named_parameters():
                is_input_projection = name in (
                    "embedding.weight", "embedding.bias", "embedding_out.weight",
                    "embedding_out.bias", "neighbor_emb.embedding.weight",
                    "neighbor_emb.embedding.bias",
                )
                param.requires_grad = bool(is_input_projection and train_cfg.get("train_input_projections_stage_one", True))
            for param in dynamics.encoders.parameters():
                param.requires_grad = True
            if hasattr(dynamics, "decoders"):
                for param in dynamics.decoders.parameters():
                    param.requires_grad = False
        else:
            for param in pl_module.ddpm.parameters():
                param.requires_grad = True
        # Refresh the optimizer param groups if the optimizer exists.
        if isinstance(optimizer, list):
            optimizer = optimizer[0]
        if optimizer is not None:
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if param.grad is not None:
                        param.grad = None

    def on_train_epoch_start(self, trainer: Trainer, pl_module: SBModule) -> None:
        if self.stage_one_epochs > 0 and trainer.current_epoch < self.stage_one_epochs:
            self._apply_stage(pl_module, 1)
        else:
            self._apply_stage(pl_module, 2)


class EffectiveBatchAccumulationCallback(Callback):
    """NOT used for accumulation scheduling itself; see ``accumulate_grad_batches``.

    The dynamic edge sampler yields variable micro-batch sizes (by edge budget),
    so the fixed ``accumulate_grad_batches`` integer is computed at launch from
    the mean dynamic micro-batch count: ``accumulate = max(1, round(B_eff /
    mean_micro_batch))``. This callback only logs the effective batch size per
    optimizer step for the run summary.
    """

    def __init__(self):
        self.micro_counts: List[int] = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if batch_idx == 0:
            self.micro_counts = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        n = int(batch[0][0]["size"].shape[0])
        self.micro_counts.append(n)

    def on_train_epoch_end(self, trainer, pl_module):
        if self.micro_counts:
            mean_micro = float(np.mean(self.micro_counts))
            pl_module.log("train_mean_micro_batch", mean_micro, rank_zero_only=True)


# ---------------------------------------------------------------------------
# Config loading / model construction
# ---------------------------------------------------------------------------
def load_arm_config(config_path: Optional[str] = None, arm_name: Optional[str] = None,
                    graph_resolution: str = "knn") -> Dict[str, Any]:
    """Load a config JSON (merged over the single-source defaults) or build from arm name."""
    if config_path:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        name = raw.get("arm_name", arm_name or "arm0_knn32_transfer")
        base = default_arm_config(name, graph_resolution=graph_resolution)
        cfg = deep_merge(base, raw)
    else:
        if not arm_name:
            raise ValueError("either config_path or arm_name is required")
        cfg = default_arm_config(arm_name, graph_resolution=graph_resolution)
    return cfg


def resolve_graph_resolution_from_record(record_path: Optional[str]) -> str:
    """Read the winning graph resolution recorded by the selection step."""
    if not record_path:
        return "knn"
    path = Path(record_path)
    if not path.is_file():
        return "knn"
    data = json.loads(path.read_text(encoding="utf-8"))
    resolution = data.get("winner_graph_resolution")
    if resolution not in ("knn", "radius"):
        return "knn"
    return resolution


def build_sb_module(cfg: Dict[str, Any], pretrained_checkpoint: Optional[str]) -> tuple:
    """Build ``SBModule`` for one arm; returns ``(module, transfer_report)``."""
    model_config = copy.deepcopy(cfg["model_config"])
    node_nfs = [16, 16, 16]
    condition_nf = int(cfg.get("condition_nf", 6))
    embed_dim = int(cfg["embed_dim"])
    initialization = cfg.get("initialization", "random")
    transfer_report: Optional[Dict[str, Any]] = None
    source = None
    if initialization == "pretrained_transfer":
        if not pretrained_checkpoint:
            raise ValueError("pretrained_transfer arm requires --pretrained-checkpoint")
        state_dict, _hp = load_pretrained_states(pretrained_checkpoint)
        new_rbf_state = None
        if model_config.get("radial_basis", "exponential") != "exponential":
            basis_probe = LEFTNet(
                radial_basis=model_config["radial_basis"],
                num_radial=int(model_config["num_radial"]),
                cutoff=float(model_config["cutoff"]),
                radial_r_min=float(model_config.get("radial_r_min", 0.8)),
                radial_r_max=float(model_config.get("radial_r_max", 6.0)),
            )
            new_rbf_state = {
                "radial_emb.means": basis_probe.radial_emb.means.detach().clone(),
                "radial_emb.betas": basis_probe.radial_emb.betas.detach().clone(),
            }
        source, transfer_report = build_transfer_source(
            state_dict,
            new_embed_dim=embed_dim,
            new_condition_nf=condition_nf,
            new_node_feature_dim=13,
            new_rbf_state=new_rbf_state,
        )
    module = SBModule(
        model_config=model_config,
        optimizer_config=cfg["optimizer_config"],
        training_config=cfg["training_config"],
        node_nfs=node_nfs,
        edge_nf=0,
        condition_nf=condition_nf,
        fragment_names=["R", "TS", "P"],
        pos_dim=3,
        update_pocket_coords=True,
        condition_time=True,
        edge_cutoff=None,
        norm_values=(1.0, 1.0, 1.0),
        norm_biases=(0.0, 0.0, 0.0),
        noise_schedule="cosine",
        timesteps=3000,
        precision=1e-5,
        loss_type="l2",
        pos_only=True,
        process_type="BHRTP",
        model=LEFTNet,
        enforce_same_encoding=None,
        scales=[1.0, 2.0, 1.0],
        source=source,
        fixed_idx=[0, 2],
        mapping="R+P->TS",
        mapping_initial="RP",
        nfe=int(cfg.get("evaluation_config", {}).get("nfe", 25)),
        beta_max=0.3,
        ot_ode=True,
        power=0.5,
        inv_power=1.0,
        sigma=0.0,
        ts_guess=False,
        graph_config=cfg["graph_config"],
    )
    module.arm_name = cfg["arm_name"]
    module.bh_config = cfg
    module.transfer_report_summary = summarize_transfer(transfer_report) if transfer_report else None
    return module, transfer_report


def compute_accumulate_grad_batches(cfg: Dict[str, Any], module: SBModule, output_dir: Path) -> Dict[str, Any]:
    """Work out the gradient-accumulation factor for ``effective_batch_size``.

    The edge-budgeted sampler packs a variable number of reactions per micro
    batch. We compute the distribution of micro-batch sizes for one shuffled
    epoch (the sampler is deterministic with seed 42), take the mean number of
    reactions per micro batch, and set
    ``accumulate = max(1, round(effective_batch_size / mean_micro_batch))``.
    """
    training_cfg = cfg["training_config"]
    effective_batch = int(training_cfg.get("effective_batch_size", 16))
    sampler_cfg = dict(training_cfg["sampler_config"])
    if sampler_cfg.get("mode") != "edge":
        mean_count = float(sampler_cfg.get("max_num", 1))
        accum = max(1, int(round(effective_batch / max(mean_count, 1))))
        return {"mean_micro_batch": mean_count, "accumulate_grad_batches": accum,
                "effective_batch_size": effective_batch}
    from reactot.utils.sparse_graph import edge_counts_for_dataset
    from reactot.dataset.sampler import DynamicBatchSampler
    dataset = module._make_bh_dataset("train", swapping_react_prod=bool(training_cfg.get("swapping_react_prod", True)))
    counts = edge_counts_for_dataset(dataset, cfg["graph_config"])
    dataset.edge_counts = counts
    # Use the real edge sampler (same order/seed/packing as training) as the
    # single source of truth: len(sampler) == number of packed micro batches.
    sampler = DynamicBatchSampler(
        dataset=dataset,
        max_num=int(sampler_cfg["max_num"]),
        mode="edge",
        shuffle=bool(sampler_cfg.get("shuffle", True)),
        drop_last=bool(sampler_cfg.get("drop_last", False)),
    )
    batch_sizes = [len(b) for b in sampler]
    mean_micro = float(np.mean(batch_sizes)) if batch_sizes else 1.0
    max_micro = int(np.max(batch_sizes)) if batch_sizes else 1
    accum = max(1, int(round(effective_batch / mean_micro)))
    return {
        "mean_micro_batch": mean_micro,
        "max_micro_batch": max_micro,
        "n_micro_batches_per_epoch": len(batch_sizes),
        "micro_batches_per_epoch_from_sampler_len": len(sampler),
        "reactions_per_epoch": int(sum(batch_sizes)),
        "accumulate_grad_batches": accum,
        "optimizer_steps_per_epoch": float(len(batch_sizes)) / float(accum),
        "effective_batch_size": effective_batch,
        "effective_batch_realized": accum * mean_micro,
    }


# ---------------------------------------------------------------------------
# Convergence check at chunk boundaries + time-capped chunk training
# ---------------------------------------------------------------------------
def read_val_loss_trend(log_dir: Path) -> Dict[str, Any]:
    """Read the CSVLogger metrics across all ``version_*`` runs and summarise the trend.

    Every chunk creates a new ``version_N`` directory; the trend must aggregate
    all of them (not just the stale ``version_0``). Rows are de-duplicated by
    epoch, keeping the last occurrence (the newest version wins).
    """
    import csv
    import re

    versions = []
    for path in log_dir.glob("*/version_*/metrics.csv"):
        match = re.search(r"version_(\d+)", str(path))
        if match:
            versions.append((int(match.group(1)), path))
    if not versions:
        return {"epochs": [], "val_loss": [], "val_rmsd_all_atom": []}
    versions.sort()
    val_loss_by_epoch: Dict[int, float] = {}
    val_rmsd_by_epoch: Dict[int, float] = {}
    for _version, metrics_csv in versions:
        with open(metrics_csv, newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("val_loss"):
                    val_loss_by_epoch[int(float(row["epoch"]))] = float(row["val_loss"])
                if row.get("val_rmsd_all_atom"):
                    val_rmsd_by_epoch[int(float(row["epoch"]))] = float(row["val_rmsd_all_atom"])
    epochs = sorted(val_loss_by_epoch)
    return {
        "epochs": epochs,
        "val_loss": [val_loss_by_epoch[e] for e in epochs],
        "val_rmsd_all_atom": [(e, val_rmsd_by_epoch[e]) for e in sorted(val_rmsd_by_epoch)],
    }


CONVERGENCE_WINDOW_EPOCHS = 5
CONVERGENCE_RELATIVE_EPS = 0.01


def is_converged(val_loss: Sequence[float], window: int = CONVERGENCE_WINDOW_EPOCHS,
                 relative_eps: float = CONVERGENCE_RELATIVE_EPS) -> Dict[str, Any]:
    """Convergence criterion: no meaningful relative improvement over the trailing window.

    ``window`` = number of trailing validation epochs considered; converged when
    the last loss improves on the best loss of the preceding ``window - 1``
    epochs by less than ``relative_eps`` (fraction) - i.e.
    ``abs(relative_improvement) < relative_eps``, so a worsening plateau (a
    large negative improvement) is NOT converged. Fewer than ``window`` epochs
    is never converged.
    """
    if len(val_loss) < window:
        return {"converged": False, "relative_improvement": None, "window": window,
                "relative_eps": relative_eps}
    tail = val_loss[-(window):]
    reference = min(tail[:-1])
    current = tail[-1]
    if reference <= 0:
        rel = 0.0
    else:
        rel = float((reference - current) / reference)
    return {"converged": bool(abs(rel) < relative_eps), "relative_improvement": rel,
            "window": window, "relative_eps": relative_eps}


def run_convergence_check(output_dir: Path, chunk_epochs: int) -> Dict[str, Any]:
    """Print/return the val-loss trend at a chunk boundary."""
    trend = read_val_loss_trend(output_dir / "lightning_logs")
    val_loss = trend["val_loss"]
    criterion = is_converged(val_loss)
    report = {
        "chunk_epochs": int(chunk_epochs),
        "n_val_epochs": len(val_loss),
        "val_loss_first": val_loss[0] if val_loss else None,
        "val_loss_last": val_loss[-1] if val_loss else None,
        "val_loss_best": min(val_loss) if val_loss else None,
        "val_loss_trend_last_5": val_loss[-5:],
        "val_rmsd_all_atom_trend": trend["val_rmsd_all_atom"][-5:],
        "converged": criterion["converged"],
        "relative_improvement": criterion["relative_improvement"],
        "convergence_window_epochs": criterion["window"],
        "convergence_relative_eps": criterion["relative_eps"],
    }
    print("CONVERGENCE_CHECK", json.dumps(report, sort_keys=True))
    return report


class TimeLimitCallback(Callback):
    """Stop a chunk cleanly when its wall-clock budget is exhausted (resumable)."""

    def __init__(self, max_seconds: float):
        self.max_seconds = float(max_seconds)
        self._start = None

    def on_train_start(self, trainer, pl_module):
        self._start = time.time()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self._start is not None and (time.time() - self._start) >= self.max_seconds:
            print(f"TIME_LIMIT reached after {time.time() - self._start:.1f}s at batch {batch_idx}; stopping chunk")
            trainer.should_stop = True

    def on_validation_end(self, trainer, pl_module):
        if self._start is not None and (time.time() - self._start) >= self.max_seconds:
            trainer.should_stop = True


class ValidationRmsdCallback(Callback):
    """Periodic validation-RMSD readout on a fixed deterministic val subset.

    Uses the sparse-graph 1-shot sampler on the ``validation_sample_max_batches``
    smallest-edge val reactions so each epoch's readout is cheap and comparable
    across epochs. Logs ``val_rmsd_all_atom`` (mean) for checkpoint selection.
    """

    def __init__(self, every_n_epochs: int = 1, max_reactions: int = 8, nfe: int = 25):
        self.every_n_epochs = max(1, int(every_n_epochs))
        self.max_reactions = int(max_reactions)
        self.nfe = int(nfe)
        self._val_indices = None

    def on_validation_epoch_start(self, trainer, pl_module):
        pass

    def on_validation_epoch_end(self, trainer, pl_module):
        epoch = int(trainer.current_epoch)
        if (epoch + 1) % self.every_n_epochs != 0:
            return
        try:
            from reactot.evaluate.evaluate_bh_pilot import sample_batch_positions, resolve_evaluation_config
            from reactot.dataset.bh_rtp_ts1x import ProcessedBHRTPTS1x
            from reactot.evaluate.bh_eval_metrics import kabsch_rmsd_elementwise
            dataset = ProcessedBHRTPTS1x(
                data_dir=pl_module.training_config.get("datadir") or None,
                split="val", include_non_clean=False,
            )
            if self._val_indices is None:
                sizes = np.array([int(dataset[i]["size_0"]) for i in range(len(dataset))])
                self._val_indices = np.argsort(sizes)[: self.max_reactions].tolist()
            eval_cfg = {"nfe": self.nfe, "ot_ode": True, "solver": "ddpm"}
            was_training = pl_module.training
            pl_module.eval()
            rmsds = []
            device = next(pl_module.parameters()).device
            with torch.no_grad():
                for idx in self._val_indices:
                    meta = dataset.get_sample_metadata(idx)
                    reps, conds = dataset.collate_fn([dataset[idx]])
                    reps = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in r.items()} for r in reps]
                    conds_dev = {"condition": conds["condition"].to(device), "reaction_id": conds["reaction_id"],
                                 "swapped": conds["swapped"].to(device)}
                    pred = sample_batch_positions(pl_module, reps, conds_dev, eval_cfg)
                    rmsds.append(kabsch_rmsd_elementwise(pred, meta["ts_pos"]))
            mean_rmsd = float(np.mean(rmsds))
            pl_module.log("val_rmsd_all_atom", mean_rmsd, rank_zero_only=True)
            print(f"VAL_RMSD_READOUT epoch={epoch} n={len(rmsds)} mean_all_atom_rmsd={mean_rmsd:.4f}")
            if was_training:
                pl_module.train()
        except Exception as exc:  # never crash training on a diagnostic readout
            print(f"VAL_RMSD_READOUT_FAILED epoch={epoch}: {exc}")


def default_trainer_max_epochs(cfg: Dict[str, Any], start_epoch: int = 0,
                               return_info: bool = False, max_epochs_override: Optional[int] = None):
    """Compute the Lightning ``max_epochs`` for the current resumable chunk.

    Policy (locked): each chunk trains at most
    ``min(chunk_max_epochs, total_max_epochs - start_epoch)`` epochs and is
    additionally wall-clock capped by ``chunk_max_seconds``. The arm's total
    epoch budget is ``min(max_epochs, stage_one_epochs + stage_two_epochs)``.

    Returns the trainer max_epochs (absolute epoch count, so a resumed chunk
    stops at the chunk boundary), or the full info dict when ``return_info``.
    """
    tc = cfg["training_config"]
    total_max_epochs = int(max_epochs_override if max_epochs_override is not None else tc.get("max_epochs", 100))
    stage_one = int(tc.get("stage_one_epochs", 0))
    stage_two = int(tc.get("stage_two_epochs", 0))
    if stage_one + stage_two > 0:
        total_max_epochs = min(total_max_epochs, stage_one + stage_two)
    chunk_max_epochs = int(tc.get("chunk_max_epochs", 50))
    remaining = max(0, total_max_epochs - start_epoch)
    chunk_epochs = min(chunk_max_epochs, remaining) if remaining > 0 else 0
    trainer_max_epochs = start_epoch + chunk_epochs
    if return_info:
        return {
            "total_max_epochs": total_max_epochs,
            "chunk_epochs": chunk_epochs,
            "trainer_max_epochs": trainer_max_epochs,
            "start_epoch": start_epoch,
            "chunk_max_epochs": chunk_max_epochs,
        }
    return trainer_max_epochs


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
def build_trainer(module: SBModule, cfg: Dict[str, Any], output_dir: Path,
                  accumulate_grad_batches: int, max_epochs: Optional[int] = None,
                  precision: str = "bf16-mixed", chunk_seconds: Optional[float] = None,
                  validate_rmsd_every: Optional[int] = None,
                  output_name: Optional[str] = None) -> Trainer:
    training_cfg = cfg["training_config"]
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    callbacks: List[Callback] = [
        ModelCheckpoint(
            monitor="val_loss",
            mode="min",
            dirpath=str(ckpt_dir),
            filename="bh-epoch{epoch:03d}-valloss{val_loss:.4f}",
            auto_insert_metric_name=False,
            save_top_k=3,
            save_last=True,
            every_n_epochs=1,
        ),
        LearningRateMonitor(logging_interval="epoch"),
        StageSchedulerCallback(stage_one_epochs=int(training_cfg.get("stage_one_epochs", 0))),
        EffectiveBatchAccumulationCallback(),
    ]
    if bool(training_cfg.get("ema", False)):
        # EMA of the trainable parameters (upstream EMACallback; decay is the
        # standard weight kept on the old EMA, ema_new = decay*ema + (1-decay)*w).
        # The callback swaps the EMA weights into the module for validation and
        # copies them back into the module at the end of training; the saved
        # checkpoints carry the EMA state through ``EMACallback.state_dict``.
        from reactot.trainer.ema import EMACallback

        callbacks.append(EMACallback(
            pl_module=module,
            decay=float(training_cfg.get("ema_decay", 0.999)),
        ))
    # Early stopping patience is bounded by the scheduler's max epochs (never
    # "never fires"); the default config also uses a fixed epoch budget.
    patience_cfg = training_cfg.get("early_stopping_patience")
    patience = int(patience_cfg) if patience_cfg else int(max_epochs or training_cfg.get("max_epochs", 100))
    callbacks.append(EarlyStopping(monitor="val_loss", mode="min", patience=patience, verbose=False))
    if chunk_seconds is not None and chunk_seconds > 0:
        callbacks.append(TimeLimitCallback(chunk_seconds))
    if validate_rmsd_every is None:
        validate_rmsd_every = int(training_cfg.get("validation_sample_every_n_epochs", 5))
    if validate_rmsd_every and validate_rmsd_every > 0:
        callbacks.append(ValidationRmsdCallback(
            every_n_epochs=validate_rmsd_every,
            max_reactions=int(training_cfg.get("validation_sample_max_reactions", 8)),
            nfe=int(training_cfg.get("validation_sample_nfe", 25)),
        ))
    logger = CSVLogger(save_dir=str(output_dir / "lightning_logs"), name=output_name or "bh_pilot")
    epochs = int(max_epochs if max_epochs is not None else training_cfg.get("max_epochs", 100))
    return Trainer(
        max_epochs=epochs,
        accelerator="gpu",
        devices=[0],
        precision=precision,
        deterministic=False,
        log_every_n_steps=10,
        callbacks=callbacks,
        logger=logger,
        accumulate_grad_batches=int(accumulate_grad_batches),
        gradient_clip_val=training_cfg.get("gradient_clip_val"),
        use_distributed_sampler=False,
        num_sanity_val_steps=0,
        check_val_every_n_epoch=max(1, int(training_cfg.get("validation_every_n_epochs", 1))),
    )


def run_training(cfg: Dict[str, Any], output_dir: Optional[str], pretrained_checkpoint: Optional[str],
                 max_epochs: Optional[int] = None, precision: Optional[str] = None,
                 data_directory: Optional[str] = None, resume_from: Optional[str] = None,
                 chunk_seconds: Optional[float] = None,
                 validate_rmsd_every: Optional[int] = None) -> Dict[str, Any]:
    """Build and train one arm (or one resumable chunk of it); returns a summary dict."""
    if data_directory:
        cfg["training_config"]["datadir"] = data_directory
    elif not cfg["training_config"].get("datadir"):
        cfg["training_config"]["datadir"] = os.environ.get("BH_RTP_DIR", "")
    if not cfg["training_config"]["datadir"]:
        raise ValueError("set --data-directory or $BH_RTP_DIR to the bh_rtp.v1 directory")
    if output_dir is None:
        raise ValueError("--output-directory is required (external gitignored directory)")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    precision = precision or cfg["training_config"].get("precision", "bf16-mixed")
    # persist the resolved config (no re-resolution surprises across chunks)
    cfg_path = out / "resolved_config.json"
    if not cfg_path.is_file():
        cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")

    pl.seed_everything(int(cfg["training_config"].get("seed", 42)), workers=True)
    start_epoch = 0
    if resume_from:
        # Resume from a Lightning checkpoint: the checkpoint's hyper_parameters
        # carry the same graph config; fail loudly if they disagree.
        ckpt_meta = torch.load(resume_from, map_location="cpu", weights_only=False)
        ckpt_graph = (ckpt_meta.get("hyper_parameters", {}) or {}).get("graph_config")
        if ckpt_graph is None or dict(ckpt_graph) != dict(cfg["graph_config"]):
            raise ValueError(f"resume checkpoint graph_config {ckpt_graph} != config {cfg['graph_config']}")
        if ckpt_meta.get("arm_name", cfg["arm_name"]) not in (cfg["arm_name"], None):
            raise ValueError("resume checkpoint arm mismatch")
        start_epoch = int(ckpt_meta.get("epoch", 0)) + 1
        module = SBModule.load_from_checkpoint(resume_from, map_location="cpu")
        module.train()
        transfer_report = None
    else:
        module, transfer_report = build_sb_module(cfg, pretrained_checkpoint)
    module.train()
    param_counts = count_module_parameters(module)

    # Resumable chunk policy: each chunk trains at most
    # min(chunk_max_epochs, remaining epochs) and at most chunk_max_seconds
    # wall-clock (default cap 50 epochs / 12 h, locked owner policy).
    chunk_info = default_trainer_max_epochs(cfg, start_epoch=start_epoch, return_info=True,
                                            max_epochs_override=max_epochs)
    total_max_epochs = chunk_info["total_max_epochs"]
    chunk_epochs = chunk_info["chunk_epochs"]
    trainer_max_epochs = chunk_info["trainer_max_epochs"]
    if chunk_seconds is None:
        chunk_seconds = float(cfg["training_config"].get("chunk_max_seconds", 43200))
    chunk_seconds = min(float(chunk_seconds), float(cfg["training_config"].get("chunk_max_seconds", 43200)))

    accum_info = compute_accumulate_grad_batches(cfg, module, out)
    trainer = build_trainer(module, cfg, out, accum_info["accumulate_grad_batches"],
                            max_epochs=trainer_max_epochs, precision=precision,
                            chunk_seconds=chunk_seconds, validate_rmsd_every=validate_rmsd_every)

    summary: Dict[str, Any] = {
        "arm_name": cfg["arm_name"],
        "graph_config": cfg["graph_config"],
        "embed_dim": cfg["embed_dim"],
        "initialization": cfg["initialization"],
        "parameter_counts": param_counts,
        "transfer_summary": getattr(module, "transfer_report_summary", None),
        "accumulation": accum_info,
        "precision": precision,
        "max_epochs": total_max_epochs,
        "chunk_start_epoch": start_epoch,
        "chunk_epochs_this_chunk": chunk_epochs,
        "chunk_seconds": chunk_seconds,
        "resume_from": resume_from,
        "config": cfg,
    }
    t0 = time.time()
    trainer.fit(module, ckpt_path=resume_from)
    summary["wall_seconds"] = time.time() - t0
    summary["best_checkpoint"] = trainer.checkpoint_callback.best_model_path
    summary["best_val_loss"] = float(trainer.checkpoint_callback.best_model_score or float("nan"))
    summary["last_checkpoint"] = trainer.checkpoint_callback.last_model_path
    summary["epochs_trained_this_chunk"] = int(trainer.current_epoch) - start_epoch
    summary["convergence_check"] = run_convergence_check(
        out, chunk_epochs=int(trainer.current_epoch) - start_epoch
    )
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one arm of the bh-pilot sparse LEFTNet 4-arm pilot.")
    parser.add_argument("--config", default=None, help="Path to an arm config JSON.")
    parser.add_argument("--arm-name", default=None, choices=sorted(ARM_SPECS.keys()))
    parser.add_argument("--graph-resolution", default="knn", choices=["knn", "radius"],
                        help="Winning graph resolution for arms whose graph is WINNER.")
    parser.add_argument("--graph-selection-record", default=None,
                        help="Path to graph_selection.json (overrides --graph-resolution).")
    parser.add_argument("--pretrained-checkpoint", default=None,
                        help="Path to reactot-pretrained.ckpt (required for transfer arms).")
    parser.add_argument("--output-directory", required=True, help="External gitignored output directory.")
    parser.add_argument("--data-directory", default=None, help="bh_rtp.v1 directory (default: $BH_RTP_DIR).")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override the arm's max_epochs.")
    parser.add_argument("--precision", default=None, help="Lightning precision (default bf16-mixed).")
    parser.add_argument("--resume-from", default=None,
                        help="Resume from a Lightning checkpoint (e.g. <out>/checkpoints/last.ckpt).")
    parser.add_argument("--chunk-seconds", type=float, default=None,
                        help="Wall-clock cap for this resumable chunk (e.g. 43200 = 12 h).")
    parser.add_argument("--validate-rmsd-every", type=int, default=None,
                        help="Run the validation-RMSD readout every N epochs (default from config).")
    parser.add_argument("--dump-config", action="store_true", help="Write the resolved config and exit.")
    args = parser.parse_args()

    graph_resolution = args.graph_resolution
    if args.graph_selection_record:
        graph_resolution = resolve_graph_resolution_from_record(args.graph_selection_record)
    cfg = load_arm_config(args.config, args.arm_name, graph_resolution=graph_resolution)
    if args.dump_config:
        out = Path(args.output_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "resolved_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(cfg, indent=2, sort_keys=True))
        return
    summary = run_training(
        cfg, args.output_directory, args.pretrained_checkpoint,
        max_epochs=args.max_epochs, precision=args.precision, data_directory=args.data_directory,
        resume_from=args.resume_from, chunk_seconds=args.chunk_seconds,
        validate_rmsd_every=args.validate_rmsd_every,
    )
    print(json.dumps({k: summary[k] for k in ("arm_name", "parameter_counts", "transfer_summary",
                                              "accumulation", "wall_seconds", "best_checkpoint",
                                              "last_checkpoint", "convergence_check")}, indent=2))


if __name__ == "__main__":
    main()

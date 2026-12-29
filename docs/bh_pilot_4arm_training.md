# 4-arm `bh-pilot` sparse LEFTNet experiment (ticket #10)

Phase A implementation notes for the locked #6 experiment matrix on `bh_rtp.v1`.
Everything here is repo-relative; all run outputs stay outside git.

## Locked decisions implemented

| Decision | Where |
|---|---|
| Same-PES `bh_rtp.v1`, clean rows only (1,911 = 1,439 / 259 / 213) | `reactot/dataset/bh_rtp_ts1x.py` (`ProcessedBHRTPTS1x`, wraps the #9 `ProcessedBHRTP`, `include_non_clean=False`), `assert_clean_counts` |
| 12 elements `H..I`, `condition_nf=6` (total charge + 5-class TS one-hot), scaled atomic-number feature (`Z / 53`) | `bh_rtp_ts1x.py`; `node_nfs = [16, 16, 16]` |
| Sparse aligned 3-fragment graphs: `kNN-32` and `6 A` radius | `reactot/utils/sparse_graph.py` (`build_aligned_three_fragment_graph`) |
| Sparse graph cannot read the target TS (`TS` edges use the midpoint prior) | `EnSB._build_graph`; leakage tests in `tests/test_bh_pilot_4arm.py` |
| Edge-budgeted dynamic sampler `mode="edge"`, `E_max=150,000` | `reactot/dataset/sampler.py` + `sparse_graph.edge_counts_for_dataset` |
| `bf16` AMP, gradient accumulation to `B_eff=16`, `R<->P` swap augmentation | `TRAINING_DEFAULTS` in `reactot/trainer/bh_config_defaults.py`; `train_bh_pilot.compute_accumulate_grad_batches` |
| 12-element encoder surgery preserving 99.991% of pretrained weights, widened `embed_dim=16` variant | `reactot/model/checkpoint_surgery.py` (`build_transfer_source`) |
| Linear Gaussian / Bessel RBF `[0.8, 6.0] A`, `num_rbf=96` (Arm 2/3); pretrained `exp(-r)` RBF (Arm 0/1) | `reactot/model/radial_basis.py` + `LEFTNet(radial_basis=...)` |
| Vectorized / fragment-wise `LEFTNet` node-frame assembly | `LEFTNet.assemble_nodemask_vectorized`, `frame_assembly="fragment"` |
| Stage-1 encoder warmup -> Stage-2 full fine-tune | `train_bh_pilot.StageSchedulerCallback`, `SBModule.configure_optimizers` (encoder vs backbone LR groups) |
| 1-shot deterministic evaluation (headline), 5-resampling Repaint (secondary), optional noise-seed sweep (diagnostic) | `reactot/evaluate/evaluate_bh_pilot.py`, `bh_eval_metrics.py` |
| `1:1` Kabsch RMSD (all-atom, heavy-atom, reaction-center Pd/reactive), Pd coordination/bond + clash gates | `reactot/evaluate/bh_eval_metrics.py` |

## Stability fix carried by this PR

The pretrained `LEFTNet` was trained on Transition1x (`N <= 23`). Its
`EquiMessage` sums messages over the per-atom neighbour degree without any
degree normalisation (`aggregate` = plain scatter-sum). At `bh-pilot` sizes
(`N` up to 224; kNN-32 gives up to 32 intra-fragment neighbours per atom) the
6-layer pretrained backbone diverges geometrically (measured: output magnitude
`1e7`-`1e13` at `N=47` with the unnormalised sum, and NaNs at `N>=40`).

`EquiMessage` therefore has an optional `degree_normalization_exponent`
(default `0.0`, so the vanilla dense path is unchanged). The BH configs set
`0.5` (`1/sqrt(degree)` on the summed messages), which keeps the pretrained
weights finite (`out ~ 9` at `N=47`, matching the magnitude at the
Transition1x training scale). This is recorded in the checkpoint config.

## Configs

`configs/bh_pilot_4arm/*.json` are generated from
`reactot/trainer/bh_config_defaults.py` (single source of defaults, full-word
keys) via `python -m reactot.trainer.write_bh_arm_configs`.

- `arm0_knn32_transfer`: kNN-32, transfer, `embed_dim=6`, exponential RBF.
- `arm1_radius6_transfer`: 6 A radius, transfer, `embed_dim=6`, exponential RBF.
- `arm2_widened_linear_rbf_transfer`: winner graph, transfer, `embed_dim=16`,
  linear Gaussian RBF `[0.8, 6.0]` (num_rbf 96).
- `arm3_scratch_leftnet`: winner graph, random init, `embed_dim=16`, same
  linear RBF.

The graph winner is chosen by the deterministic rule in
`GRAPH_SELECTION_RULE` (`reactot/evaluate/evaluate_bh_pilot.py:choose_winning_graph`):
lower mean all-atom 1-shot RMSD on the clean validation split; a tie picks
kNN-32. Arms 2/3 read the winner from `--graph-selection-record` or
`--graph-resolution`.

## Training (resumable chunks)

```bash
python -m reactot.trainer.train_bh_pilot \
  --config configs/bh_pilot_4arm/arm0_knn32_transfer.json \
  --pretrained-checkpoint reactot-pretrained.ckpt \
  --data-directory "$BH_RTP_DIR" \
  --output-directory "$RUN_DIR" \
  --max-epochs 60
```

Chunk policy (owner-locked): each chunk trains at most
`min(chunk_max_epochs=50, remaining epochs)` epochs and at most 43,200 s
(12 h) wall-clock, whichever comes first; the arm's total budget is
`min(max_epochs, stage_one_epochs + stage_two_epochs)`. So the Stage-1 Arm-0
command above runs epochs 0–49 then stops (chunk boundary); resume:
`--resume-from "$RUN_DIR/checkpoints/last.ckpt"` trains epochs 50–59. Each
chunk prints a `CONVERGENCE_CHECK {...}` JSON block aggregating the latest
`version_N` CSVLogger run (val_loss trend, best val_loss, val RMSD trend,
`relative_improvement` over the trailing 5-epoch window, `converged = rel < 0.01`)
and periodic `VAL_RMSD_READOUT` lines. The training/validation/test edge
sampler uses `drop_last=False` (every clean reaction is visited exactly once
per epoch); validation/test loaders are sequential and unshuffled.

Edge-mode `DynamicBatchSampler.__len__` equals the exact packed batch count
(len(sampler) == len(list(sampler)) == the greedy packing the iterator yields),
so PyTorch Lightning's default `limit_*_batches=1.0` epoch truncation at
len(dataloader) visits every reaction exactly once: Arm 0 kNN-32 gives
738 micro-batches/epoch for train (2,878 reactions = 1,439 × R↔P swap),
70 for val (259), 53 for test (213). Gradient accumulation is set from the
same sampler: Arm 0 mean 3.90 reactions/micro-batch → `accumulate=4`,
effective batch 15.60 (~184.5 optimizer steps/epoch); Arm 1 radius-6 Å gives
1,118 micro-batches/epoch, mean 2.57 → `accumulate=6`, effective batch 15.45
(~186.3 optimizer steps/epoch).

**Sampler order is fixed across epochs (intended for this pilot):** the
`DynamicBatchSampler` uses `RandomSampler(generator=manual_seed(42))`, so the
shuffled order is identical every epoch; the packed-batch cache
(`_edge_packed_batches`) freezes that packing for the lifetime of the sampler
instance. Identity across epochs is deliberate: it makes the edge-budgeted
batch composition, the `accumulate_grad_batches` factor and the
micro-batches/epoch count reproducible chunk-to-chunk and across arms (and the
train loop is deterministic given the same weights/seed). Per-epoch reshuffle
is not enabled in this pilot; if wanted later it should be a separate, explicit
`reshuffle_each_epoch` flag (e.g. seed + epoch in the `RandomSampler`
generator, cache invalidated per epoch) and is intentionally not changed here.

Note: `SBModule.val_loader_no_swap` (with `max_batch=8` from the legacy
key `validation_sample_max_batches`) is an inert legacy path for `BHRTP` — the
upstream TS1x `eval_rmsd` loop that consumed it is skipped for BH
(`_legacy_eval_enabled()` is False); BH validation RMSD comes from
`ValidationRmsdCallback` and the evaluator CLI.

EMA is enabled in all arm configs (`ema: true`, `ema_decay: 0.999`): the
upstream `EMACallback` is attached by `build_trainer`, swaps the EMA weights in
for validation, and writes EMA weights into the module at the end of training.
A Lightning checkpoint stores the live weights in `state_dict` and the EMA
weights in `callbacks.EMACallback.state_dict_ema`. The evaluator selects the
weights explicitly with `--ema-weights ema` (default: loads the EMA state into
the module; falls back to live only if the checkpoint has no EMA state, and
records `weights_used` in the JSON) or `--ema-weights live`.

## Evaluation

```bash
python -m reactot.evaluate.evaluate_bh_pilot \
  --checkpoint "$RUN_DIR/checkpoints/<best>.ckpt" \
  --data-directory "$BH_RTP_DIR" --split test \
  --sampling-mode deterministic-1shot \
  --ema-weights ema \
  --determinism-check \
  --output-json "$RUN_DIR/eval/test_1shot.json" \
  --output-markdown "$RUN_DIR/eval/test_1shot.md"
```

Evaluation defaults (nfe, solver, gates, `z_feature_mode`/`z_feature_scale`) come
from the checkpoint `hyper_parameters`/`training_config`; a checkpoint without
a `graph_config` is rejected rather than silently evaluated on a different
graph.

Gate notes:
- `pd_coordination_ratio = 1.45` (single overall multiplier on the Cordero
  radius sum `r_d + r_Pd`; calibrated: the 6,588 reference clean TS Pd contacts
  have max ratio 1.3697; the builder's donor-Pd scale is 1.45).
- `pd_bond_tolerance_angstrom = 0.35`, `clash_distance_threshold = 0.8 A`.
- `rmsd_pd` is the Pd displacement under the all-atom Kabsch alignment (not a
  1-atom Kabsch, which is identically 0).
- `seed_sweep_eval` perturbs the sampling prior (midpoint + mean-removed
  Gaussian noise, `prior_override`) and is diagnostic only; the graph/features
  keep the unperturbed midpoint prior.

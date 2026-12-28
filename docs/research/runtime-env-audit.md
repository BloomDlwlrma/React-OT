# Linux GPU Runtime Environment Audit: React-OT & OA-ReactDiff

> **Audit Scope**: Pure static code/checkpoint audit and read-only Linux GPU host capability check for [BloomDlwlrma/React-OT#5](https://github.com/BloomDlwlrma/React-OT/issues/5).
> **Base Commit (`origin/main`)**: [`6dfccd0112cf6b504da80ad2516ff8e5ab8bade1`](https://github.com/BloomDlwlrma/React-OT/tree/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1)
> **Cross-Repo Baseline**: Upstream [`chenruduan/OAReactDiff`](https://github.com/chenruduan/OAReactDiff) (read-only reference checkout)

---

## Executive Summary & Verdict

**Verdict: Use TWO separate isolated Python 3.11 virtual environments** (`reactot-py311` and `oareactdiff-py311`) built on the same glibc-2.31-verified CUDA 12.4 wheel stack (`torch==2.4.0+cu124`, `torchvision==0.19.0+cu124`, PyG `pt24cu124` wheels, `numpy==1.26.4`).

**Four concrete findings drive this verdict:**

1. **Hard editable-install distribution collision (`oa_reactdiff`)**: Both [`React-OT/pyproject.toml`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/pyproject.toml#L7-L10) and `OAReactDiff/pyproject.toml` declare the identical PEP 621 distribution name `name = "oa_reactdiff"`. Running `pip install -e .` for both repositories inside one virtual environment causes `pip` to **uninstall the first distribution** when installing the second, breaking imports for the evicted repository. In addition, `React-OT` ships a stale [`oa_reactdiff/_version.py`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/oa_reactdiff/_version.py#L1) directory that shadows `OAReactDiff`'s real `oa_reactdiff` package whenever `React-OT` precedes `OAReactDiff` on `sys.path`.
2. **PyTorch Lightning 1.x vs 2.x split between inference and training**:
   - Both pretrained checkpoints (`reactot-pretrained.ckpt` and `pretrained-ts1x-diff.ckpt`) were serialized by **`pytorch-lightning==1.8.6`** and pickle module class globals (`reactot.model.leftnet` / `oa_reactdiff.model.leftnet`) inside `hyper_parameters`.
   - Although [`React-OT/env.yaml`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L20) pins `pytorch-lightning==2.4.0`—which works for `SBModule.load_from_checkpoint` inference in [`evaluation.py`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/evaluation.py#L31-L34) and [`reactot/run_model.py`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/run_model.py#L221-L224)—**unmodified training (`Trainer.fit`) in BOTH repos fails with 4 hard PL 2.x errors** (`validation_epoch_end`/`training_epoch_end` removed, `configure_gradient_clipping(..., optimizer_idx, ...)` signature break, `Trainer(replace_sampler_ddp=False)` removed, and `Trainer(strategy=None)` rejected).
   - Unmodified training in either repo requires **PL 1.x** (`pytorch-lightning==1.9.5` or `1.8.6` plus `setuptools<81` for `pkg_resources`); keeping two isolated environments lets `OAReactDiff` remain unmodified on PL 1.x while `React-OT` can either run unpatched on PL 1.9.5 or migrate cleanly to PL 2.4.0.
3. **Hard `numpy<2` requirement**: Both [`reactot/analyze/rmsd.py`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L33) and `oa_reactdiff/analyze/rmsd.py` call `np.math.factorial(c)`. `np.math` was removed in NumPy 2.0 (`AttributeError`). Pin **`numpy==1.26.4`**.
4. **Ada Lovelace (`sm_89`) + Ubuntu 20.04 (glibc 2.31) binary floor/ceiling**:
   - `OAReactDiff`'s original `torch==1.12.1` (CUDA 11.3/11.6) lacks Ada Lovelace (`sm_89`) kernels and is non-viable on modern Ada GPUs.
   - `torch>=2.6` flips `torch.load(weights_only=True)` by default, breaking PL 1.x unpickling of both checkpoints' `LEFTNet` class references, and newer `cu128` wheels risk exceeding glibc 2.31 (`manylinux_2_28` / `manylinux_2_34` boundaries).
   - **`torch==2.4.0+cu124` + `torchvision==0.19.0+cu124` + PyG `pt24cu124` wheels** sit cleanly inside the exact viable window (native `sm_89` CUDA 12.4 support, `weights_only=False` default, prebuilt `cp311` wheels verified on Ubuntu 20.04 / glibc 2.31).
   - **Critical `timm` pitfall**: Both repos import `timm` in `trainer/ema.py`. Because `timm` depends on `torchvision`, installing `timm` without first pinning `torchvision==0.19.0+cu124` from the PyTorch `cu124` index causes `pip` to pull latest PyPI `torchvision` + latest `torch`, silently destroying the `cu124`/`pt24cu124` ABI lock.

---

## 1. Static Dependency & Import Audit (`React-OT`)

### 1.1 Declared Packaging & Environment Files

| File | Key Declarations & Issues |
|---|---|
| [`env.yaml`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L1-L42) | `python=3.10.14`; pip pins `numpy==1.26.4`, `pytorch-lightning==2.4.0`, `torch==2.2.1`; unpinned `torch_geometric`, `torch-scatter`, `torch-sparse`, `torch-cluster`, `pymatgen`, `ase`, `wandb`, `networkx`, `torchdiffeq`, `colored-traceback`, `ipdb`, `lmdb`, `rich`, `timm`. **Omits** `pandas`, `scikit-learn`, `rdkit`, `torchvision`, and CUDA wheel index URLs (`torch-scatter` builds from source without `-f https://data.pyg.org/whl/...`). |
| [`pyproject.toml`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/pyproject.toml#L1-L85) | `requires-python = ">=3.10"`; `build-system` requires `setuptools>=61.0`, `versioningit~=2.0`; **no `[project].dependencies` declared** (empty). **Bug**: `[project] name = "oa_reactdiff"` ([L7](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/pyproject.toml#L7)) and `[tool.versioningit.write] file = "oa_reactdiff/_version.py"` ([L85](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/pyproject.toml#L85)) were never renamed after forking from `OAReactDiff`. |
| [`requirements.txt`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/requirements.txt#L1-L8) | Production service pins only: `tos==2.8.1`, `ase==3.23.0`, `pandas==2.2.3`, `numpy==1.26.4`, `ipdb==0.13.13`, `pymatgen==2024.11.13`, `requests`, `kafka-python==2.0.2` (missing `fastapi` despite `service_ot.py` importing it). |
| [`docker/Dockerfile`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/docker/Dockerfile#L1-L28) | Python `3.10.16` base; installs `requirements.txt`, then unpinned `torch`, `torch_geometric`, `pytorch-lightning`, `torchdiffeq`, and source-compiled `torch_scatter` (`build-essential`, `libomp-dev`). |
| [`oa_reactdiff.egg-info/PKG-INFO`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/oa_reactdiff.egg-info/PKG-INFO#L1-L15) & [`top_level.txt`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/oa_reactdiff.egg-info/top_level.txt#L1) | Checked-in build metadata confirming distribution `Name: oa_reactdiff` exports top-level package `reactot`. |
| [`setup.cfg`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/setup.cfg#L1-L22) | Formatting/coverage config only (no install metadata). |

### 1.2 Complete Third-Party Import Inventory (`React-OT`, 55 source files scanned)

| Package | Usage Tier | Where Imported (verified anchors) | Notes |
|---|---|---|---|
| `torch` | **Core** | 37 files (`reactot/`, `evaluation.py`) | `torch.cross` without `dim=` warning in `leftnet.py` |
| `numpy` | **Core** | 27 files | **Must be `<2.0`** (`np.math.factorial` in `rmsd.py`) |
| `torch_scatter` | **Core** | 8 files: [`_utils.py#L6`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/_utils.py#L6), [`en_diffusion.py#L7`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_diffusion.py#L7), [`en_sb.py#L8`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L8), [`confidence.py#L5`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/confidence.py#L5), [`egnn_dynamics.py#L6`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/egnn_dynamics.py#L6), [`potential.py#L7`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/potential.py#L7), [`leftnet.py#L10`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L10), [`util_funcs.py#L5`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/util_funcs.py#L5) | Uses `scatter`, `scatter_mean`, `scatter_add`, `scatter_sum`, `segment_coo`, `segment_csr` |
| `torch_geometric` | **Core** | 5 files: [`leftnet.py#L9`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L9) (`MessagePassing`), [`sampler.py#L25`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/sampler.py#L25) (`DataLoader`, `DynamicBatchSampler`), [`ff_lmdb.py#L15`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/ff_lmdb.py#L15) (`Batch`), [`potential.py#L8`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/potential.py#L8) (`Data`), [`potential_module.py#L7`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L7) (`DataLoader`) | Pure-Python wheel; `torch_sparse`, `torch_cluster`, `torch_spline_conv` are **NOT imported** anywhere |
| `pytorch_lightning` | **Core** | 5 files: [`pl_trainer.py#L14`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L14), [`train_rpsb_ts1x.py#L8-L12`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L8-L12), [`ema.py#L10-L14`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/ema.py#L10-L14), [`potential_module.py#L9`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L9), [`sample_datasets.py#L3`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/sampling/sample_datasets.py#L3) | See Section 1.3 for PL 1.x vs 2.x incompatibilities |
| `torchmetrics` | **Core** | [`pl_trainer.py#L15-L16`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L15-L16), [`potential_module.py#L10`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L10) | `BinaryAccuracy`, `BinaryAUROC`, `BinaryF1Score`, `BinaryPrecision`, `BinaryCohenKappa`, `PearsonCorrCoef`, `SpearmanCorrCoef`, `MeanAbsoluteError`, `MeanAbsolutePercentageError`, `CosineSimilarity` |
| `torchdiffeq` | **Core** | [`en_sb.py#L22`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L22) | `odeint` for ODE solver inference/sampling |
| `pymatgen` | **Core** | [`rmsd.py#L4-L6`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L4-L6), [`pre_process.py#L1-L3`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/pre_process.py#L1-L3), [`geomopt.py#L9-L11`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/geomopt.py#L9-L11) | `Molecule`, `XYZ`, `KabschMatcher`, `BruteForceOrderMatcher`, `GeneticOrderMatcher`, `HungarianOrderMatcher` |
| `ase` | **Core** | [`_utils.py#L8-L11`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/_utils.py#L8-L11), [`pre_process.py#L4`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/pre_process.py#L4), [`run_model.py#L4`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/run_model.py#L4) | `ase.io.read`, `Atoms`, `NEB.idpp_interpolate`, `EMT`, `ase.optimize.MDMin` |
| `pandas` | **Core** | [`pl_trainer.py#L10`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L10) | Imported unconditionally by `pl_trainer.py` (omitted from `env.yaml`!) |
| `tqdm` | **Core** | [`en_sb.py#L4`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L4), [`pl_trainer.py#L29`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L29) | Progress bars |
| `ipdb` | **Core (accidental)** | [`en_sb.py#L24`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L24), [`train_rpsb_ts1x.py#L17`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L17) | Unconditional top-level `from ipdb import set_trace as debug` in `en_sb.py` -> **required even for inference** |
| `rich` | **Eval** | [`evaluation.py#L9-L10`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/evaluation.py#L9-L10) | Logging handler in `evaluation.py` |
| `timm` | **Train** | [`ema.py#L15`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/ema.py#L15) | `get_state_dict`, `unwrap_model` (pulls `torchvision`!) |
| `wandb` | **Train** | [`train_rpsb_ts1x.py#L11`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L11) (`WandbLogger`) | Required by `train_rpsb_ts1x.py` (offline mode supported via `WANDB_MODE=disabled`) |
| `colored_traceback` | **Train** | [`train_rpsb_ts1x.py#L18`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L18) | Unconditional top-level import in `train_rpsb_ts1x.py` |
| `rdkit`, `networkx` | **Utility** | [`xyz2mol.py#L17-L30`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/xyz2mol.py#L17-L30) | XYZ-to-molecule graph perception utility |
| `lmdb`, `scikit-learn` | **Optional (FF)** | [`ff_lmdb.py#L12`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/ff_lmdb.py#L12), [`potential_module.py#L11`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L11) | Only used by `PotentialModule` / LMDB datasets |
| `pyscf`, `molSimplify` | **Optional (DFT)** | [`geomopt.py#L3-L8`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/geomopt.py#L3-L8) | Optional DFT geometry optimization utility |
| `fastapi`, `tos`, `yarp`, `plotly` | **Optional (Service/NB)** | [`service_ot.py#L1-L5`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/service_ot.py#L1-L5), [`appmain.py#L1-L5`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/appmain.py#L1-L5), [`test_integrator.ipynb#L20-L38`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/test_integrator.ipynb#L20-L38) | Not needed for research training/evaluation (`test_integrator.ipynb` also contains stale `from oa_reactdiff...` imports) |

*(Note: `e3nn`, `openbabel`, `hydra`, `omegaconf`, `opt_einsum`, `einops`, `geomloss`, `pot`/`ot`, `pyarrow`, `xtb`, `matplotlib` are **not imported** in `React-OT`; `scipy` is a transitive dependency of `pymatgen`/`ase`/`scikit-learn`.)*

### 1.3 Version-Sensitive API Audit (`React-OT`)

#### A. PyTorch Lightning 1.x vs 2.x (Verified against `pytorch-lightning` `1.8.6`, `1.9.5`, and `2.4.0` wheel sources)

| API / Pattern | Locations in `React-OT` | Behavior on PL 1.8.6 / 1.9.5 | Behavior on PL 2.4.0 |
|---|---|---|---|
| `validation_epoch_end` & `training_epoch_end` | [`pl_trainer.py#L442-L453`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L442-L453), [`#L699-L705`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L699-L705), [`#L1122-L1145`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L1122-L1145), [`potential_module.py#L188-L194`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L188-L194) | Supported | **HARD FAIL** (`NotImplementedError` raised by `configuration_validator.py` on `Trainer.fit()`/`validate()`) |
| `configure_gradient_clipping(self, optimizer, optimizer_idx, gradient_clip_val, gradient_clip_algorithm)` | [`pl_trainer.py#L455-L461`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L455-L461), [`#L707-L713`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L707-L713), [`#L1147-L1153`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L1147-L1153), [`potential_module.py#L196-L202`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L196-L202) | Supported | **HARD FAIL** (`TypeError`: `optimizer_idx` argument removed in PL 2.0) |
| `Trainer(..., replace_sampler_ddp=False)` | [`train_rpsb_ts1x.py#L279`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L279) | Supported | **HARD FAIL** (`TypeError`: renamed to `use_distributed_sampler=False` in PL 2.0) |
| `Trainer(..., strategy=None)` (single-GPU branch) | [`train_rpsb_ts1x.py#L253-L254`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L253-L254), [`#L270`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L270) | Supported | **HARD FAIL** (`ValueError: You selected an invalid strategy name: strategy=None` in `accelerator_connector.py`; requires `strategy="auto"`) |
| `SBModule.load_from_checkpoint(...)` (inference) | [`evaluation.py#L31-L34`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/evaluation.py#L31-L34), [`run_model.py#L221-L224`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/run_model.py#L221-L224) | Supported on `torch==2.4.0` (calls bare `torch.load`; **breaks on `torch>=2.6`**) | Supported on `torch==2.4.0` (`cloud_io.py` passes `weights_only=False` explicitly) |
| `pkg_resources` import in `pytorch_lightning/__init__.py` | Transitive (PL 1.x wheel) | Requires **`setuptools<81`** (`pkg_resources` removed in `setuptools>=82`) | Not imported at runtime (only in `__setup__.py`) |
| `torch._six` myth check | Verified directly on wheels | **NOT present** in `1.8.6` or `1.9.5` wheels (`0` matches) | Not present |

#### B. Checkpoint Serialization Audit (Read-Only Zip/Pickle Inspection)

| Checkpoint | Size | Saved by PL Version | Pickled Custom Globals in `hyper_parameters` | Implications |
|---|---|---|---|---|
| `React-OT/reactot-pretrained.ckpt` | 40.72 MB | **`1.8.6`** | `reactot.model.leftnet` (`LEFTNet` class ref) | Requires `reactot` importable AND `weights_only=False` (safe on `torch==2.4.0`; fails under `torch>=2.6` default unless `weights_only=False` is passed). |
| `OAReactDiff/pretrained-ts1x-diff.ckpt` | 203.21 MB | **`1.8.6`** | `oa_reactdiff.model.leftnet` (`LEFTNet` class ref); also embeds `EMACallback` (`state_dict_ema`) | Requires `oa_reactdiff` importable AND `weights_only=False`. |

#### C. `torch`, `torch_geometric`/`torch_scatter`, and `numpy` APIs

- **`torch`**:
  - `torch.cross(a, b)` called **without `dim=`** at [`reactot/model/leftnet.py#L696`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L696), [`#L701`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L701), [`#L773-L775`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L773-L775), [`#L835`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L835), [`#L840`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L840). Works in `torch==2.4.0` with a deprecation `UserWarning` (explicit `dim=1` / `dim=-1` is already used in [`util_funcs.py#L14`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/util_funcs.py#L14)).
  - Zero uses of `torch.compile`, `torch.cuda.amp`, `torch.symeig`, `torch.qr`, `torch.eig`, `torch.solve`, or `torch.cholesky`.
- **`torch_geometric` / `torch_scatter`**:
  - Only `torch_geometric` (`MessagePassing`, `Data`, `Batch`, `DataLoader`, `DynamicBatchSampler`) and `torch_scatter` (`scatter`, `scatter_mean`, `scatter_add`, `scatter_sum`, `segment_coo`, `segment_csr`) are imported.
  - Note: [`reactot/model/util_funcs.py#L123`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/util_funcs.py#L123) implements `radius_graph_pbc` directly using `segment_coo`/`segment_csr` ([L305](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/util_funcs.py#L305), [L316](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/util_funcs.py#L316)), NOT `torch_cluster.radius_graph`.
  - Prebuilt `pt24cu124` wheels exist for `cp310` and `cp311` on `https://data.pyg.org/whl/torch-2.4.0+cu124.html` (`torch_scatter-2.1.2+pt24cu124`, `pyg_lib-0.4.0+pt24cu124`, `torch_sparse-0.6.18+pt24cu124`, `torch_cluster-1.6.3+pt24cu124`, `torch_spline_conv-1.2.2+pt24cu124`).
- **`numpy`**:
  - **Hard NumPy 2.0 blocker**: [`reactot/analyze/rmsd.py#L33`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L33) uses `np.math.factorial(c)` (removed in NumPy 2.0).
  - No `np.float`, `np.int`, `np.bool`, `np.object`, or `np.str` usage anywhere in either repo.
  - Pin **`numpy==1.26.4`** (matches `React-OT/env.yaml`, `React-OT/requirements.txt`, and `torch==2.4.0` ABI).

---

## 2. Cross-Repo Comparison: `React-OT` vs `OAReactDiff`

### 2.1 Dependency & API Divergence Matrix

| Dimension | `React-OT` (Fork) | `OAReactDiff` (Upstream Baseline) | Reference Verified Stack (Ubuntu 20.04 / glibc 2.31) | Conflict / Action |
|---|---|---|---|---|
| **Python** | `env.yaml`: `3.10.14`; `pyproject.toml`: `>=3.10` | `env.yaml`/CI: `3.10.4`; `pyproject.toml`: `>=3.10` | **Python `3.11.18`** (`cp311`) | Both repos are clean on **Python 3.11** (modern `pymatgen`/`ase`/`scipy` drop 3.10 in latest releases; pinned 2025/2026 wheels support `cp311`). |
| **PyPI Distribution Name** | `name = "oa_reactdiff"` ([`pyproject.toml#L7`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/pyproject.toml#L7)) | `name = "oa_reactdiff"` (`pyproject.toml#L7`) | N/A | **HARD COLLISION** for `pip install -e .` in a shared venv. |
| **Top-level Package / Stub** | `reactot/` **plus stub** `oa_reactdiff/_version.py` | `oa_reactdiff/` | N/A | `React-OT/oa_reactdiff/` shadows `OAReactDiff/oa_reactdiff/` if `React-OT` precedes it on `sys.path`. |
| **`torch` & CUDA** | `env.yaml`: `torch==2.2.1` | `env.yaml`: `pytorch=1.12.1` (no `sm_89` Ada support!) | **`torch==2.4.0+cu124`** | Standardize both on **`torch==2.4.0+cu124`** (+ **`torchvision==0.19.0+cu124`** for `timm`). |
| **PyG / `torch_scatter`** | `torch_geometric`, `torch_scatter` (`scatter*`, `segment_coo/csr`) | `torch_geometric` (`MessagePassing`), `torch_scatter` (`scatter*`) | `torch-geometric==2.7.0`, `torch-scatter==2.1.2+pt24cu124` (+ full `pt24cu124` suite) | Fully aligned on **`pt24cu124`** wheels. |
| **`pytorch-lightning`** | `env.yaml`: `2.4.0` (inference OK; **training broken on 2.x!**) | `env.yaml`: `1.8.6` (CI & training require 1.x) | Not installed in ref env | **Primary version split**: unpatched training in *both* repos requires PL 1.x (`1.9.5` or `1.8.6` + `setuptools<81`); `React-OT` inference or patched training uses PL `2.4.0`. |
| **`numpy`** | `1.26.4` (`np.math.factorial` in `rmsd.py#L33`) | Unpinned (`np.math.factorial` in `rmsd.py#L38`) | **`numpy==1.26.4`** | Hard pin **`numpy==1.26.4`** (`<2.0`) in both. |
| **`torchdiffeq`** | **Required** (`en_sb.py#L22`) | Listed in `env.yaml`, **not imported** | `torchdiffeq==0.2.5` | Install `torchdiffeq==0.2.5` in `React-OT` env. |
| **`ase`** | **Required** (`_utils.py`, `pre_process.py`, `run_model.py`) | Listed in `env.yaml`, **not imported** | `ase==3.29.0` | Install `ase==3.29.0` (or `3.23.0`) in `React-OT` env. |
| **`e3nn`** | Commented out, **not imported** | **Required for `demo.py#L8` / notebook** (`from e3nn import o3`) | `e3nn==0.5.7` | Install `e3nn==0.5.7` in `OAReactDiff` env. |
| **`openbabel`** | Commented out, **not imported** | **Required for `demo.py#L526`** (`from openbabel import pybel`) | `openbabel-wheel==3.1.1.22` (`manylinux_2_17`) | Install `openbabel-wheel==3.1.1.22` in `OAReactDiff` env (avoids conda dependency). |
| **`timm`** | `ema.py#L15` (`get_state_dict`, `unwrap_model`; `ModelEmaV2` inlined) | `ema.py#L13-L14` (`get_state_dict`, `unwrap_model`, `ModelEmaV2`) | Not in ref env | Both work with `timm==1.0.12` **only after pinning `torchvision==0.19.0+cu124`**. |
| **`pymatgen`, `pandas`, `scipy`** | Core (`rmsd.py`, `pre_process.py`, `pl_trainer.py`) | Core (`rmsd.py`, `pl_trainer.py`, `demo.py`) | `pymatgen==2025.6.14`, `pandas==2.3.2`, `scipy==1.17.1` | Fully aligned (note: `scipy==1.13.1` is `manylinux_2_17`; `1.17.1` is `manylinux_2_27/2_28`, both work on glibc 2.31). |
| **`rdkit`, `networkx`** | Utility (`xyz2mol.py`) | Utility (`xyz2mol.py`) | `rdkit==2025.3.5` (`manylinux_2_28`), `networkx==3.6.1` | Fully aligned; `rdkit==2025.3.5` verified on glibc 2.31. |
| **`rich`, `ipdb`, `colored-traceback`** | `evaluation.py`, `en_sb.py` (unconditional `ipdb`!), `train_rpsb_ts1x.py` | Listed in `env.yaml`, **not imported** | `tqdm==4.66.4` | Required in `React-OT` env. |
| **`plotly`, `py3Dmol`, `scikit-learn`** | `scikit-learn` in `potential_module.py`; `plotly` in notebook | `demo.py` / `OA-ReactDiff.ipynb` (`plotly`, `py3Dmol`, `KMeans`) | `scikit-learn==1.7.1`, `plotly==7.3.0` | Install in `OAReactDiff` env (and `scikit-learn` optionally in `React-OT`). |
| **Upstream Script Quirks** | `train_rpsb_ts1x.py` has 4 PL 2.x breaks; `test_integrator.ipynb` imports stale `oa_reactdiff.*` | `train_ts1x.py` & `train_confidence_ts1x.py` use bare `from pl_trainer import ...` (CWD-sensitive) and `train_confidence_ts1x.py#L18` imports non-existent `MACE` from `oa_reactdiff.model`. | N/A | Documented for downstream runs; do not modify read-only `OAReactDiff`. |

### 2.2 Detailed Mechanics of the `oa_reactdiff` Editable-Install Collision

```text
React-OT/pyproject.toml      --> [project] name = "oa_reactdiff"   (exports top_level: reactot + stub oa_reactdiff/_version.py)
OAReactDiff/pyproject.toml   --> [project] name = "oa_reactdiff"   (exports top_level: oa_reactdiff)
```

If both repos are installed into a single environment via `pip install -e`:
1. `pip install --no-deps -e /path/to/React-OT` installs `oa_reactdiff-0.0.1` pointing to `React-OT` (making `import reactot` work).
2. `pip install --no-deps -e /path/to/OAReactDiff` resolves the **same distribution name `oa_reactdiff`**, logs `Found existing installation: oa_reactdiff 0.0.1; Uninstalling oa_reactdiff-0.0.1`, and deletes `React-OT`'s editable finder hook. `import reactot` immediately fails with `ModuleNotFoundError`.
3. Even if one repo is added manually via a `.pth` file or `PYTHONPATH`, whenever `React-OT` is CWD or listed before `OAReactDiff` on `sys.path`, Python resolves `import oa_reactdiff` to the **empty implicit namespace package `React-OT/oa_reactdiff/`** (which contains only `_version.py`), raising `ModuleNotFoundError: No module named 'oa_reactdiff.trainer'`.

---

## 3. Target Linux GPU Host Profile & Wheel Compatibility

Read-only capability probe of the target Linux GPU host confirms:

| Capability | Verified Host Profile | Implication for Wheel Selection |
|---|---|---|
| **OS & Kernel** | Ubuntu 20.04 LTS (Focal Fossa), Linux kernel `5.4.0-216-generic` (`x86_64`) | System `/usr/bin/python3` is `3.8.10` (too old for `requires-python >= 3.10`). Use the host's standalone Python `3.11.18` interpreter via `python3.11 -m venv`. |
| **glibc** | **`2.31`** (`Ubuntu GLIBC 2.31`) | Compatible with `manylinux_2_17` / `manylinux2014`, `manylinux_2_27`, and `manylinux_2_28` wheels. **Incompatible** with `manylinux_2_34+` / newer `cu128` builds. |
| **GPU & Driver** | NVIDIA RTX 5880 Ada Generation (`sm_89`, 46 GB VRAM), Driver `570.158.01` (supports up to CUDA `12.8`) | Driver 570.x is backwards-compatible with **`cu124`** runtime wheels; Ada `sm_89` requires `torch>=2.0` (`cu118`/`cu121`/`cu124`). |
| **Compilers & System Libs** | `gcc`/`g++ 9.4.0`, `libgomp.so.1`, `libGL.so.1`, `libXrender.so.1` | Prebuilt wheels avoid compilation; RDKit/OpenBabel shared libs load cleanly. |
| **Wheel ABI Verification** | Verified against an existing Python `3.11.18` virtual environment on the same host | Confirmed clean on glibc 2.31: `torch==2.4.0+cu124`, `pyg-lib==0.4.0+pt24cu124`, `torch-scatter==2.1.2+pt24cu124`, `torch-sparse==0.6.18+pt24cu124`, `torch-cluster==1.6.3+pt24cu124`, `torch-spline-conv==1.2.2+pt24cu124`, `torch-geometric==2.7.0`, `numpy==1.26.4`, `rdkit==2025.3.5`, `openbabel-wheel==3.1.1.22`, `pyarrow==17.0.0`, `ase==3.29.0`, `pymatgen==2025.6.14`, `e3nn==0.5.7`, `torchdiffeq==0.2.5`, `scipy==1.17.1`, `scikit-learn==1.7.1`, `pandas==2.3.2`, `networkx==3.6.1`, `tqdm==4.66.4`, `setuptools==79.0.1`. |
| **Wheel Index Verification** | Live check against PyTorch `cu124` and PyG `pt24cu124` indexes | Confirmed `cp310` and `cp311` `linux_x86_64` wheels exist for `torch-2.4.0+cu124`, `torchvision-0.19.0+cu124`, and all 5 PyG extension packages (`+pt24cu124`). |

---

## 4. Shared vs Separate Environment Analysis

| Criterion | **Option A: 2 Separate Venvs (Recommended)** | **Option B: 1 Shared Venv (Conditional Fallback)** |
|---|---|---|
| `pip install -e .` cleanliness | Clean `pip install --no-deps -e .` in each repo; zero collisions. | **Broken out of the box** (`name = "oa_reactdiff"` collision); requires renaming `React-OT/pyproject.toml` + deleting `React-OT/oa_reactdiff/` OR fragile `.pth`/`PYTHONPATH` hacks. |
| `oa_reactdiff` namespace safety | Zero shadowing risk; each venv sees only its own repo. | High shadowing risk if `React-OT` is CWD or precedes `OAReactDiff` on `sys.path`. |
| PyTorch Lightning lifecycle | `oareactdiff-py311` stays on PL `1.9.5` (or `1.8.6`) + `setuptools==79.0.1` for unmodified upstream tests/training; `reactot-py311` can use PL `1.9.5` (unpatched training) OR upgrade independently to PL `2.4.0` once `pl_trainer.py` & `train_rpsb_ts1x.py` are migrated. | Forces both repos onto the same PL major version (`1.9.5` for unpatched training, or `2.4.0` inference-only). |
| Disk & install speed | ~3.5 GB per venv (~7 GB total); second venv installs in <60 s from shared `~/.cache/pip` wheel cache. | ~4.0 GB total (saves ~3 GB — negligible on >200 GB free disk). |
| In-process side-by-side comparison | Run each model in its own subprocess/venv and exchange `.xyz`/`.npz`/JSON artifacts (standard, reproducible). | Allows importing `reactot` and `oa_reactdiff` in one Python process (only after resolving the collision above). |

**Decision**: Adopt **Option A (Two Separate Python 3.11 Virtual Environments)** using `python3.11 -m venv` + `pip` (no conda solver needed; reuses shared pip wheel cache).

---

## 5. Concrete Pinned Install Specifications

> **Do not execute during this audit.** Run these commands in the implementation phase on the target Linux GPU host, substituting `/path/to/python3.11`, `$VENV_ROOT`, `/path/to/React-OT`, and `/path/to/OAReactDiff`.

### 5.1 Environment 1: `reactot-py311` (`React-OT`)

#### PyTorch Lightning Mode Choice for `reactot-py311`
- **Track 1A — Unpatched Full Functionality (Inference + Training without code edits)**: pin `pytorch-lightning==1.9.5`, `torchmetrics==1.4.3`, `setuptools==79.0.1`.
  - *Why `1.9.5` over `1.8.6`*: `1.9.5` is the final 1.x release with PyTorch 2.0+ support, retains all 4 legacy training APIs (`validation_epoch_end`, `training_epoch_end`, `configure_gradient_clipping(..., optimizer_idx, ...)`, `replace_sampler_ddp=False`, `strategy=None`), has zero `torch._six` references, and loads `1.8.6` checkpoints cleanly on `torch==2.4.0`.
- **Track 1B — Modern PL 2.4.0 (Inference out-of-the-box; requires ~40-line PL 2.x migration PR before `train_rpsb_ts1x.py` training)**: pin `pytorch-lightning==2.4.0`, `torchmetrics==1.4.3`.

```bash
# 1. Create isolated Python 3.11 venv
/path/to/python3.11 -m venv "$VENV_ROOT/reactot-py311"
VENV="$VENV_ROOT/reactot-py311"

# 2. Pin build tooling (<81 preserves pkg_resources if using PL 1.x)
"$VENV/bin/python" -m pip install --upgrade "pip==24.0" "setuptools==79.0.1" "wheel"

# 3. Install PyTorch + torchvision (cu124) FIRST so timm cannot pull newer torch/torchvision
"$VENV/bin/pip" install \
  --index-url https://download.pytorch.org/whl/cu124 \
  "torch==2.4.0+cu124" \
  "torchvision==0.19.0+cu124"

# 4. Install PyG compiled extensions (pt24cu124) + torch-geometric
"$VENV/bin/pip" install \
  -f https://data.pyg.org/whl/torch-2.4.0+cu124.html \
  "pyg-lib==0.4.0+pt24cu124" \
  "torch-scatter==2.1.2+pt24cu124" \
  "torch-sparse==0.6.18+pt24cu124" \
  "torch-cluster==1.6.3+pt24cu124" \
  "torch-spline-conv==1.2.2+pt24cu124" \
  "torch-geometric==2.7.0"

# 5. Install pinned scientific, chemistry, and training/eval dependencies
#    Choose PL track: "pytorch-lightning==1.9.5" (Track 1A: unpatched train+eval)
#                 OR "pytorch-lightning==2.4.0" (Track 1B: eval + post-migration train)
"$VENV/bin/pip" install \
  "numpy==1.26.4" \
  "scipy==1.17.1" \
  "pandas==2.3.2" \
  "pyarrow==17.0.0" \
  "scikit-learn==1.7.1" \
  "pymatgen==2025.6.14" \
  "ase==3.29.0" \
  "rdkit==2025.3.5" \
  "networkx==3.6.1" \
  "pytorch-lightning==1.9.5" \
  "torchmetrics==1.4.3" \
  "torchdiffeq==0.2.5" \
  "timm==1.0.12" \
  "tqdm==4.66.4" \
  "rich==13.9.4" \
  "wandb==0.18.7" \
  "ipdb==0.13.13" \
  "colored-traceback==0.4.2" \
  "lmdb==1.5.1" \
  "pytest==8.3.4" \
  "versioningit~=2.0"

# 6. Editable install of React-OT (--no-build-isolation avoids pulling setuptools>=82)
"$VENV/bin/pip" install --no-deps --no-build-isolation -e /path/to/React-OT

# 7. Smoke verification
"$VENV/bin/python" -c "
import torch, torch_scatter, torch_geometric, pytorch_lightning as pl, numpy as np
import pymatgen, ase, rdkit, torchdiffeq, timm, reactot
from reactot.trainer.pl_trainer import SBModule
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print('pl:', pl.__version__, 'numpy:', np.__version__, 'np.math.factorial(4):', np.math.factorial(4))
print('reactot:', reactot.__file__)
"
```

### 5.2 Environment 2: `oareactdiff-py311` (`OAReactDiff`)

```bash
# 1. Create isolated Python 3.11 venv (reuses pip cache for torch/PyG wheels)
/path/to/python3.11 -m venv "$VENV_ROOT/oareactdiff-py311"
VENV="$VENV_ROOT/oareactdiff-py311"

# 2. Pin build tooling (<81 required for PL 1.x pkg_resources)
"$VENV/bin/python" -m pip install --upgrade "pip==24.0" "setuptools==79.0.1" "wheel"

# 3. Install PyTorch + torchvision (cu124)
"$VENV/bin/pip" install \
  --index-url https://download.pytorch.org/whl/cu124 \
  "torch==2.4.0+cu124" \
  "torchvision==0.19.0+cu124"

# 4. Install PyG compiled extensions (pt24cu124) + torch-geometric
"$VENV/bin/pip" install \
  -f https://data.pyg.org/whl/torch-2.4.0+cu124.html \
  "pyg-lib==0.4.0+pt24cu124" \
  "torch-scatter==2.1.2+pt24cu124" \
  "torch-sparse==0.6.18+pt24cu124" \
  "torch-cluster==1.6.3+pt24cu124" \
  "torch-spline-conv==1.2.2+pt24cu124" \
  "torch-geometric==2.7.0"

# 5. Install pinned OAReactDiff dependencies (including demo/test extras)
#    Use pytorch-lightning==1.9.5 (or 1.8.6 for strict checkpoint-version parity)
"$VENV/bin/pip" install \
  "numpy==1.26.4" \
  "scipy==1.17.1" \
  "pandas==2.3.2" \
  "pyarrow==17.0.0" \
  "scikit-learn==1.7.1" \
  "pymatgen==2025.6.14" \
  "rdkit==2025.3.5" \
  "openbabel-wheel==3.1.1.22" \
  "networkx==3.6.1" \
  "e3nn==0.5.7" \
  "pytorch-lightning==1.9.5" \
  "torchmetrics==1.4.3" \
  "timm==1.0.12" \
  "tqdm==4.66.4" \
  "wandb==0.18.7" \
  "plotly==5.24.1" \
  "py3Dmol==2.4.2" \
  "pytest==8.3.4" \
  "versioningit~=2.0"

# 6. Editable install of OAReactDiff (read-only repo: if repo must remain untouched,
#    add /path/to/OAReactDiff to a .pth file instead of running editable build!)
echo "/path/to/OAReactDiff" > "$VENV/lib/python3.11/site-packages/oa_reactdiff_local.pth"
# (Or, on a writable checkout: "$VENV/bin/pip" install --no-deps --no-build-isolation -e /path/to/OAReactDiff)

# 7. Smoke verification
"$VENV/bin/python" -c "
import torch, torch_scatter, torch_geometric, pytorch_lightning as pl, numpy as np
import pymatgen, rdkit, e3nn, timm, oa_reactdiff
from openbabel import pybel
from oa_reactdiff.trainer.pl_trainer import DDPMModule
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
print('pl:', pl.__version__, 'numpy:', np.__version__, 'oa_reactdiff:', oa_reactdiff.__file__)
"
```

> **Tip for read-only `OAReactDiff` checkout**: `pip install -e /path/to/OAReactDiff` writes `oa_reactdiff/_version.py` and `oa_reactdiff.egg-info/` into the source tree via `versioningit`. Writing a one-line `.pth` file into `site-packages` keeps the `OAReactDiff` checkout 100% clean/read-only while making `import oa_reactdiff` work identically.

### 5.3 Conditional Single-Env Recipe (Only If In-Process Co-Import Is Strictly Required)

If a future benchmark script strictly requires importing both `reactot` and `oa_reactdiff` inside the same Python process:
1. Install the union of packages from Sections 5.1 and 5.2 with **`pytorch-lightning==1.9.5` + `setuptools==79.0.1`** (for unpatched training/eval of both) into a single venv.
2. **Do NOT run `pip install -e .` for both repos** unless `React-OT/pyproject.toml` is first renamed to `name = "reactot"` and `React-OT/oa_reactdiff/` is removed.
3. Without editing either repo, wire both via ordered `.pth` entries with **`OAReactDiff` strictly ahead of `React-OT`** (and never launch Python with `CWD=/path/to/React-OT` when importing `oa_reactdiff`):
   ```bash
   printf "/path/to/OAReactDiff\n/path/to/React-OT\n" > "$VENV/lib/python3.11/site-packages/reactot_oareactdiff.pth"
   ```

---

## 6. Post-Audit Follow-Up Recommendations (Implementation Phase)

1. **Fix `React-OT/pyproject.toml` packaging debt**: Rename `[project] name` from `"oa_reactdiff"` to `"reactot"`, update `[tool.versioningit.write] file = "reactot/_version.py"`, and remove the stale `oa_reactdiff/` and tracked `oa_reactdiff.egg-info/` directories.
2. **Replace `np.math.factorial` with `math.factorial`** in [`reactot/analyze/rmsd.py#L33`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L33) to remove the NumPy 2.0 landmine.
3. **Decide PL 1.9.5 vs PL 2.4.0 for `React-OT` training**: If adopting `pytorch-lightning==2.4.0` (matching `env.yaml`), apply a dedicated migration PR covering the 4 breaks in Section 1.3A (`on_train_epoch_end`/`on_validation_epoch_end`, dropping `optimizer_idx` in `configure_gradient_clipping`, `use_distributed_sampler=False`, `strategy="auto"`).
4. **Guard `torch.cross(..., dim=-1)`** in [`reactot/model/leftnet.py`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L696-L840) to silence PyTorch 2.4 deprecation warnings and future-proof against PyTorch 2.6+.
5. **Remove unconditional `from ipdb import set_trace as debug`** at [`reactot/diffusion/en_sb.py#L24`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L24) so production inference does not require an interactive debugger package.

# Organometallic Vocabulary, Pretrained Checkpoint, and 46 GB VRAM Budget Audit

- **Tracking Issue**: [#4](https://github.com/BloomDlwlrma/React-OT/issues/4) (Roadmap: [#1](https://github.com/BloomDlwlrma/React-OT/issues/1))
- **Audited Base Commit (`origin/main`)**: `6dfccd0112cf6b504da80ad2516ff8e5ab8bade1`
- **Target Hardware**: 1x NVIDIA RTX 5880 Ada Generation (46,068 MiB total / 45,468.5 MiB PyTorch-addressable VRAM)
- **Target Dataset**: `bh-pilot` (4,117 Buchwald–Hartwig Pd-catalyzed cross-coupling conformers/TSs across 10 species classes)

---

## Executive Summary

1. **Pretrained Checkpoint Status & Vocabulary Isolation**: The official Transition1x checkpoint (`reactot-pretrained.ckpt`, tracked directly in `origin/main` and bit-for-bit identical to Zenodo `sb-pretrained.ckpt`, 42,699,153 bytes, MD5 `b1fa43a4917dbd8263996cae1d8ef83f`, SHA256 `ee3b0d21f86785ef169768ff69e16615fd8e0e14ffa59768f5517944d9870a14`) contains **10,645,911 float32 elements** (`10,645,719` trainable parameters + `192` RBF buffers) in an EMA-exported Lightning 1.8.6 checkpoint (`lr=0`, empty optimizer state). Crucially, `LEFTNet` (`10,644,939` elements, **99.991%** of the model) is **decoupled from the element vocabulary** by `BaseDynamics.encoders` (`486` params) and `BaseDynamics.decoders` (`486` params, unused in the `EnSB` position-only MSE loss). Expanding the vocabulary from 5 elements (`H, C, N, O, F`) to 12 elements (`H, C, N, O, F, Si, P, S, Cl, Br, Pd, I`) modifies only **0.009%** of checkpoint weights if `embed_dim=6` is preserved, or **0.05%** if `in_hidden_channels` is widened.
2. **Real `bh-pilot` Vocabulary & Scale Gap**: Across all 4,117 records (`456,158` atoms), `bh-pilot` contains **exactly 12 elements**: the 5 `ATOM_MAPPING` elements (`H, C, N, O, F` — noting `F` is present in 24.4% of records but was never trained in Transition1x) plus **7 new elements** (`Si, P, S, Cl, Br, Pd, I`; `Pd` in 96.6%, `P` in 93.9%, `Br` in 35.9%, `Cl` in 24.4%, `S` in 13.0%, `I` in 4.1%, `Si` in 2.1%; zero `B`). Molecular net charges span `{-1, 0, +1}` (372 anionic `DEP-TS-tBuO`, 128 cationic `DEP-TS-MTBD`/`amine_adduct`). Atom counts reach **`N = 224` (`3N = 672` packed)** in `DEP-TS-MTBD` (TS median `N = 116`, p95 `N = 169.4`, 4.70% > 170) — **5x–10x larger** than Transition1x (`N <= 23`), yielding **25x–95x** more dense edges.
3. **Hard OOM Cliff on 46 GB RTX 5880 Ada (Measured)**: Stock `React-OT` packs `(R, TS, P)` into one graph of `3N` nodes and `E = 9N^2 - 3N` directed edges and **never prunes `edge_index` to `cutoff`**. Direct RTX 5880 Ada measurements with the real 6-layer `LEFTNet` weights establish a strict linear activation cost of **`366–380 KiB/edge` (fp32)** and **`204–212 KiB/edge` (bf16 AMP)**, dropping to **`130.5 KiB/edge` (bf16 + per-layer gradient checkpointing)**. Consequently, unmodified dense 3-fragment training **OOMs at `B = 1` for `N >= 113` (fp32)**, **`N >= 151` (bf16)**, and **still OOMs at `N = 170, B = 1` even with bf16 + gradient checkpointing**. Sparse graph construction (`r = 5–6 Å` or `k = 32` kNN + aligned cross-fragment edges) is therefore **mandatory** to cover `bh-pilot` up to `N = 224`, reducing edge counts by 6x–20x and enabling `B = 2–8` on a single RTX 5880 Ada.
4. **Hidden Scale & Radial-Basis Mismatches**:
   - **Raw `Z` OOD spike**: `BaseDataset` passes unnormalized atomic number `Z` (`norm_values=(1,1,1)`). Pretrained `encoders` have strong `Z`-column weights (`||w_Z|| ~ 0.83–0.89`) calibrated on `Z in {1, 6, 7, 8}`; raw `Pd (Z=46)` and `I (Z=53)` cause a 6.6x pre-activation spike unless rescaled or replaced.
   - **Exponential `RBFEmb` starvation**: Pretrained `RBFEmb(num_rbf=96, cutoff=10.0)` spaces centers uniformly in `exp(-r)`, placing **53/96 centers (55%) below `0.8 Å`**, only **5 centers in `[2.2, 2.8) Å`** (`Pd–P/Cl/Br/I` bond lengths), **3 centers in `[2.8, 3.5) Å`** (TS forming/breaking distances), and **0 centers in `[5.0, 10.0) Å`**. Pruning intra-fragment edges at `r = 6 Å` sacrifices virtually zero active RBF support, while replacing `RBFEmb` is a high-leverage option for from-scratch or unfrozen fine-tuning arms.

---

## 1. Primary-Source Architecture & Hardcoded-Assumption Audit

All line citations below reference `origin/main` at commit `6dfccd0112cf6b504da80ad2516ff8e5ab8bade1`.

### 1.1 Data Pipeline & Forward Path Overview

1. **Fragment Representation (`R, TS, P`)**: [`BaseDataset.process_molecules`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L122-L190) stores each fragment (`0=R, 1=TS, 2=P`) as `pos [N, 3]` (independently mean-centered when `center=True`), `one_hot [N, V]` (via `atom_mapping`), `charge [N, 1]` (**raw integer atomic number `Z`, NOT formal charge**), `size`, and `mask`. [`Normalizer`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/_normalizer.py#L6-L41) applies `(x - norm_biases[j]) / norm_values[j]` in-place to `FEATURE_MAPPING = ["pos", "one_hot", "charge"]`.
2. **Encoder/Decoder Bottleneck**: [`BaseDynamics.build_encoders_decoders`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/_base.py#L79-L130) constructs three independent fragment MLPs (`encoders[0..2]`, `decoders[0..2]` when `enforce_same_encoding=None`):
   - `in_dim = node_nfs[ii] - pos_dim` (`9 - 3 = 6`: 5 one-hot + 1 atomic number `Z`).
   - `embed_dim = model_config["in_node_nf"] - int(condition_time) - condition_nf` (`8 - 1 - 1 = 6`).
   - Each `encoders[ii]` is a 2-layer `SiLU` MLP: `Linear(in_dim, 2*in_dim) -> SiLU -> Linear(2*in_dim, embed_dim)`.
   - [`EGNNDynamics.forward`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/egnn_dynamics.py#L97-L237) concatenates `[encoders[ii](h_ii), h_time, h_condition]` into an 8-channel node tensor `h` passed to `LEFTNet`.
3. **Schrödinger Bridge Dynamics & Loss**: [`EnSB.forward`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L294-L361) interpolates `x_0 = t_pos` and `x_1 = (r_pos + p_pos) / 2` along [`SBSchedule`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/_schedule.py#L254-L325) (`T=3000`, `beta_max=0.3`, `power=0.5`, `ot_ode=True`), predicts `vel = pos_final - pos`, removes batch mean per fragment, zeroes `fixed_idx=[0, 2]`, and computes **position-only MSE loss**:
   ```python
   pred = net_eps_xh[self.idx][:, : self.pos_dim]  # TS coordinates only (idx=1)
   label = self.compute_label(timestep.squeeze(), x0, xt)
   loss = F.mse_loss(pred, label)
   ```
   Notably, `LEFTNet.embedding_out` and `BaseDynamics.decoders[0..2]` execute in forward but receive **zero gradient** from `EnSB`'s loss (which is why [`train_rpsb_ts1x.py`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L252) enables `DDPStrategy(find_unused_parameters=True)`).
4. **Object-Aware `LEFTNet` Inter-Fragment Coupling vs. Graph Sparsity (Critical Finding)**:
   - [`EnSB.forward`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L304) and [`EnSB.sample`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L469) call [`get_edges_index(combined_mask, remove_self_edge=True)`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/_graph_tools.py#L9-L36) with `edge_cutoff=None`. This constructs a **fully connected graph over all `3N` atoms of `(R, TS, P)`**, creating `E = 3N(3N - 1) = 9N^2 - 3N` directed edges per reaction: `3N(N-1)` intra-fragment edges (`subgraph_mask = 1`) and `6N^2` inter-fragment edges (`subgraph_mask = 0`).
   - Inside [`LEFTNet.forward`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L742-L890), `all_edge_masks = (dist < self.cutoff) * subgraph_mask` is computed, **but `edge_index` is NEVER pruned to `all_edge_masks > 0`**! Every layer of `GCLMessage` and `EquiMessage` allocates edge tensors over the full `9N^2 - 3N` edges.
   - **Why cross-fragment edges cannot simply be deleted**: In [`EquiMessage`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L179-L265), `rbf_proj` has `bias=False` and consumes `radial_emb * all_edge_masks`, so inter-fragment edges contribute **exact zero** to vector updates (preserving independent SE(3) equivariance per fragment). In contrast, [`GCLMessage`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L129-L176) runs `edge_mlp(cat([xh_i, xh_j, edgeh]))` over **all** `edge_index` entries **without** multiplying by `all_edge_masks`, aggregating with `aggregation_method="mean"`. **This unmasked `GCLMessage` pass is the ONLY mechanism by which R and P condition TS!** Dropping all cross-fragment edges would completely decouple TS from R and P.

### 1.2 Inventory of Every Hardcoded Element, Charge, and Node-Count Assumption

| Location (pinned to `6dfccd01`) | Hardcoded Assumption | Impact on `bh-pilot` (12 elements, `N <= 224`) |
|---|---|---|
| [`datasets_config.py#L1-L7`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/datasets_config.py#L1-L7) | `ATOM_MAPPING = {1:0, 6:1, 7:2, 8:3, 9:4}` (5 elements) | `KeyError` on `Si(14), P(15), S(16), Cl(17), Br(35), Pd(46), I(53)` |
| [`base_dataset.py#L20,L135-L147`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L135-L147) | Default `atom_mapping=ATOM_MAPPING`; `charge` tensor stores raw `Z` | Fails unless custom `atom_mapping` passed; raw `Z=46, 53` OOD for pretrained encoder |
| [`transition1x.py#L43,L142-L158`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L142-L158) | Default `ATOM_MAPPING`; `if False:` forces `condition = 0` | Ignores molecular net charge `{-1, 0, +1}` even though `condition_nf=1` exists |
| [`train_rpsb_ts1x.py#L96-L107`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L96-L107) | `node_nfs = [9]*3` (`3+5+1`); `sampler_config.max_num = 2800` (`mode="node^2"`) | Must update `node_nfs = [3 + V + C]*3`; `N^2 = 50,176` triggers single-sample `max_num` warnings |
| [`pl_trainer.py#L57,L494,L746`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L746) | Default `node_nfs = [9]*3`; `eval_sample_batch` mutates `representations` in-place during `compute_loss` | Must override `node_nfs`; non-trivial `norm_values[2]` breaks `xh2pmg` if unnormalized Z is lost |
| [`sampler.py#L98-L100`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/sampler.py#L98-L100) | `self.batch_size = self.max_num // 400` assumes `N^2 ~ 400` (`N ~ 20`) | Wrong `max_batch` / `__len__` estimate for `N = 60..224` (`N^2 = 3,600..50,176`) |
| [`leftnet.py#L706-L719`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L706-L719) | `assemble_nodemask`: Python `for center in range(pos.size(0))` GPU sync loop | Scales linearly with `3*B*N` (up to 5,376 iterations at `N=224, B=8`); easy to replace with `n_frag_switch + 3*combined_mask` |
| [`leftnet.py#L644-L649,L674`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L644-L674) | Unused `distance_embedding` (28,616 params) and `last_layer` (197 params) | Dead parameters in `state_dict` (require `find_unused_parameters=True` in DDP) |
| [`en_sb.py#L97,L304,L469`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L304) | `edge_index = get_edges_index(combined_mask, remove_self_edge=True)` (ignores `dynamics.edge_cutoff`) | Hardcodes dense `9N^2 - 3N` graph; `edge_cutoff` argument in `BaseDynamics` is completely ignored |
| [`run_model.py#L12-L52,L201-L211`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/run_model.py#L12-L52) | `onehot_convert` only `{1,6,7,8}`; `allowed_atom_types={'C','H','O','N'}`; warns `N > 50`; `C2A` only `H,C,N,O,F` | Inference CLI/service rejects all non-CHNO atoms and crashes writing XYZs |
| [`sampling_tools.py#L62-L146`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/sampling_tools.py#L110-L146) | `assemble_sample_inputs` only `H,C,N,O,F`; `write_single_xyz` `C2A` dict missing `Br(35), Pd(46), I(53)` | `KeyError` when exporting predicted TS `.xyz` files during evaluation |
| [`bond_analyze.py#L5-L94`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/bond_analyze.py#L5-L94) | `bonds1` & `allowed_bonds` omit `Pd` | Only used by QM9 `check_stability`; cannot validate Pd coordination |
| [`rmsd.py#L11-L16`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L11-L16) | `xh2pmg` casts `xh[:, -1].long()` as atomic numbers for `pymatgen.Molecule` | Works for all `Z <= 118` **only if** the last column remains unnormalized integer `Z` |

Note on `oa_reactdiff/`: in this repository, `oa_reactdiff/` contains only [`oa_reactdiff/_version.py`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/oa_reactdiff/_version.py) (`__version__ = "0.0.1"`) and `oa_reactdiff.egg-info/` packaging metadata; all model, dynamics, diffusion, dataset, and trainer code lives under `reactot/`.

---

## 2. Official Checkpoint Availability & Real `state_dict` Inspection

### 2.1 Provenance & Checksums

- **Tracked in `origin/main`**: `reactot-pretrained.ckpt` (`42,699,153` bytes, 40.72 MiB).
- **Official Zenodo Release** ([README.md#L30-L31](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/README.md#L30-L31)): DOI `10.5281/zenodo.13131875` (`https://zenodo.org/records/13131875`) publishes three public files (no authentication or CAPTCHA):
  - `sb-pretrained.ckpt`: `42,699,153` bytes, `md5:b1fa43a4917dbd8263996cae1d8ef83f`, URL `https://zenodo.org/api/records/13131875/files/sb-pretrained.ckpt/content`
  - `train_rpsb_all.pkl`: `55,458,032` bytes, `md5:701a457634cce7a6cae5318e8cd18082`
  - `valid_rpsb_all.pkl`: `55,263,120` bytes, `md5:b9ca5d762fb2b621d0430faf37ad56e5`
- **Verification**: `reactot-pretrained.ckpt` in `origin/main` has MD5 `b1fa43a4917dbd8263996cae1d8ef83f` and SHA256 `ee3b0d21f86785ef169768ff69e16615fd8e0e14ffa59768f5517944d9870a14` — **bit-for-bit identical** to Zenodo `sb-pretrained.ckpt`. No other React-OT checkpoints are hosted on Zenodo record `13131875`.

### 2.2 Checkpoint Metadata & `hyper_parameters`

Inspected via `torch.load(..., map_location="cpu", weights_only=False)`:

- **Top-level keys (10)**: `epoch` (`0`), `global_step` (`200`), `pytorch-lightning_version` (`'1.8.6'`), `state_dict` (`246` tensors), `loops` (4), `callbacks` (2: `EarlyStopping`, `ModelCheckpoint` with `best_model_score=0.0564` on `val_ep_scaled_err`), `optimizer_states` (`1`, `lr=0`, empty `state` dict), `lr_schedulers` (`0`), `hparams_name` (`'kwargs'`), `hyper_parameters` (`36` keys). `datamodule_hyper_parameters` is absent (`None`).
- **EMA status**: `training_config['ema'] = False` and no `EMACallback` / `state_dict_ema` key is present. Combined with `optimizer_config={'lr': 0}`, `epoch=0`, `global_step=200`, `best_model_path='.../leftnet-ts_guess_NEBCI-xtb-ema-832fab4be59d/sb-epoch=000-val_ep_scaled_err=0.0564.ckpt'`, and empty Adam state, this confirms the released file is an **EMA-baked export** whose weights in `state_dict` are already the final smoothed inference weights.
- **Key `hyper_parameters`**:
  - `model`: pickled class reference `reactot.model.leftnet.LEFTNet` (**loader gotcha**: requires `weights_only=False` on PyTorch >= 2.6 and `reactot` importable, or direct `ckpt["state_dict"]` extraction without `SBModule.load_from_checkpoint` to avoid Lightning 1.8 vs 2.x schema friction).
  - `model_config`: `cutoff=10.0`, `num_layers=6`, `hidden_channels=196`, `num_radial=96`, `in_hidden_channels=8`, `in_node_nf=8`, `act_fn='swish'`, `reflect_equiv=True`, `legacy=True`, `update=True`, `pos_grad=False`, `pos_require_grad=False`, `single_layer_output=True`, `object_aware=True`.
  - `node_nfs=[9, 9, 9]`, `edge_nf=0`, `condition_nf=1`, `condition_time=True`, `pos_dim=3`, `fragment_names=['R', 'TS', 'P']`, `fixed_idx=[0, 2]`, `enforce_same_encoding=None`, `edge_cutoff=None`.
  - `norm_values=(1.0, 1.0, 1.0)`, `norm_biases=(0.0, 0.0, 0.0)`.
  - `mapping='R+P->TS'`, `mapping_initial='RP'`, `timesteps=3000`, `beta_max=0.3`, `power=0.5`, `inv_power=1`, `ot_ode=True`, `pos_only=True`, `loss_type='l2'`, `nfe=25`, `scales=[1.0, 2.0, 1.0]`, `swapping_react_prod=True`.

### 2.3 Parameter Breakdown by Submodule & Vocab-Dependent Tensors

Total `state_dict`: **246 float32 tensors, 10,645,911 elements** (`10,645,719` trainable parameters across `244` tensors + `192` non-trainable RBF buffer elements).

| Submodule Prefix | Elements | Share | Vocab-Dependent? | Notes |
|---|---:|---:|---|---|
| `ddpm.dynamics.model.message_layers` | 5,757,696 | 54.08% | No | 6x `EquiMessage` (hidden=196, rbf=96) |
| `ddpm.dynamics.model.gcl_layers` | 3,004,086 | 28.22% | No | 6x `GCLMessage` (unmasked cross-frag) |
| `ddpm.dynamics.model.update_layers` | 1,617,030 | 15.19% | No | 6x `EquiUpdate` |
| `ddpm.dynamics.model.out_pos` | 116,034 | 1.09% | No | `GatedEquivariantBlock(196 -> 1)` |
| `ddpm.dynamics.model.radial_lin` | 57,624 | 0.54% | No | `96 -> 196 -> 196` |
| `ddpm.dynamics.model.s2v` | 38,612 | 0.36% | No | `CFConvS2V(196)` |
| `ddpm.dynamics.model.distance_embedding` | 28,616 | 0.27% | No | **Unused dead module** (`legacy=True`) |
| `ddpm.dynamics.model.pos_expansion` | 19,502 | 0.18% | No | `3 -> 98 -> 196` |
| `ddpm.dynamics.model.embedding` | 1,764 | 0.02% | Indirect (`in_hidden_channels=8`) | `[196, 8]` + `[196]` |
| `ddpm.dynamics.model.neighbor_emb` | 1,764 | 0.02% | Indirect (`in_hidden_channels=8`) | `[196, 8]` + `[196]` |
| `ddpm.dynamics.model.embedding_out` | 1,576 | 0.01% | Indirect (`in_hidden_channels=8`) | `[8, 196]` + `[8]`; **unused in `EnSB` loss** |
| `ddpm.dynamics.encoders.{0,1,2}` | **486** | **0.0046%** | **YES (direct)** | 12 tensors: `[12, 6], [12], [6, 12], [6]` x3 |
| `ddpm.dynamics.decoders.{0,1,2}` | **486** | **0.0046%** | **YES (direct)** | 12 tensors: `[12, 6], [12], [6, 12], [6]` x3 (**unused in `EnSB` loss**) |
| `ddpm.dynamics.model.lin3` | 246 | 0.0023% | No | `3 -> 49 -> 1` |
| `ddpm.dynamics.model.last_layer` | 197 | 0.0019% | No | **Unused dead module** (`196 -> 1`) |
| `ddpm.dynamics.model.radial_emb` | 192 | 0.0018% | No (buffers) | `means [96]`, `betas [96]` (`cutoff=10.0`) |
| **Total** | **10,645,911** | **100.00%** | **972 direct (0.009%)** | **10,644,939 (99.991%) backbone intact** |

**Column-norm audit of pretrained `ddpm.dynamics.encoders.{0,1,2}.mlp.0.linear.weight` (`[12, 6]`)**:

| Input Column | Feature | `encoders.0` (R) L2 | `encoders.1` (TS) L2 | `encoders.2` (P) L2 | Diagnosis |
|---|---|---:|---:|---:|---|
| col 0 | `H` (one-hot) | 0.939 | 0.902 | 0.772 | Trained on TS1x |
| col 1 | `C` (one-hot) | 1.953 | 1.811 | 2.011 | Trained on TS1x |
| col 2 | `N` (one-hot) | 1.807 | 2.259 | 1.591 | Trained on TS1x |
| col 3 | `O` (one-hot) | 2.232 | 2.007 | 2.545 | Trained on TS1x |
| col 4 | `F` (one-hot) | 0.757 | 0.987 | 0.840 | **Untrained** (TS1x has no `F`; init-scale noise) |
| col 5 | `Z` (raw atomic #) | 0.833 | 0.828 | 0.887 | **Active!** Trained on `Z in {1,6,7,8}` -> OOD spike at `Z=46, 53` |

---

## 3. Real `bh-pilot` Element, Charge, Size, and Geometry Audit

Read-only audit of all **4,117 records** (`3,092` train / `553` val / `472` test; `0` ligand-split overlaps; `2,193` TS / `1,924` non-TS; `456,158` total atoms).

### 3.1 Observed Element Distribution (12 Elements; Zero `B` or Other Elements)

| Z | Element | Atom Count | Atom % | Records Present | Record % | Train / Val / Test Recs | In Pretrained TS1x? |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `H` | 233,400 | 51.166% | 4,117 / 4,117 | 100.00% | 3,092 / 553 / 472 | Yes (trained) |
| 6 | `C` | 186,030 | 40.782% | 4,117 / 4,117 | 100.00% | 3,092 / 553 / 472 | Yes (trained) |
| 7 | `N` | 13,846 | 3.035% | 3,742 / 4,117 | 90.89% | 2,811 / 515 / 416 | Yes (trained) |
| 8 | `O` | 7,740 | 1.697% | 3,068 / 4,117 | 74.52% | 2,219 / 464 / 385 | Yes (trained) |
| 9 | `F` | 3,214 | 0.705% | 1,006 / 4,117 | 24.44% | 704 / 153 / 149 | Slot exists, **untrained** |
| 14 | `Si` | 95 | 0.021% | 87 / 4,117 | 2.11% | 61 / 8 / 18 | **New** |
| 15 | `P` | 4,437 | 0.973% | 3,867 / 4,117 | 93.93% | 2,898 / 553 / 416 | **New** |
| 16 | `S` | 572 | 0.125% | 533 / 4,117 | 12.95% | 399 / 63 / 71 | **New** |
| 17 | `Cl` | 1,195 | 0.262% | 1,005 / 4,117 | 24.41% | 742 / 184 / 79 | **New** |
| 35 | `Br` | 1,485 | 0.326% | 1,477 / 4,117 | 35.88% | 1,154 / 125 / 198 | **New** |
| 46 | `Pd` | 3,975 | 0.871% | 3,975 / 4,117 | 96.55% | 2,978 / 536 / 461 | **New** (all non-`L`) |
| 53 | `I` | 169 | 0.037% | 169 / 4,117 | 4.10% | 128 / 24 / 17 | **New** |

**Key vocabulary observations**:
- Every non-`L` record (`3,975 / 4,117`) contains exactly 1 `Pd` atom; `P` appears in 93.9% of records (`mono_P` 3,185, `bis_P` 570, `mono_P_hetero` 112; the remaining 250 are `NHC` ligands).
- `Si` (87 records, 0.021% of atoms) and `I` (169 records, 0.037% of atoms) are rare elements present across all three splits — evaluation should stratify RMSD on `I`-containing and `Si`-containing reactions to detect underfitting.
- **No `B` (boron)** appears in `bh-pilot`. Keeping an explicit 12-element vocabulary (preserving indices `0..4 = H,C,N,O,F` for checkpoint compatibility and appending `5..11 = Si,P,S,Cl,Br,Pd,I`) cleanly matches `bh-pilot` with zero dead slots; if future Suzuki/borylation campaigns are anticipated in the same checkpoint, a 13th `B` slot can be added at config time without architectural change.

### 3.2 Net Molecular Charge & Atom-Level Formal Charges

- **Spin multiplicity**: `1` (closed-shell singlet) for all `4,117 / 4,117` records.
- **Molecular net charge**: `0` (`3,617` records, 87.9%), `-1` (`372` records, 9.0% — exclusively `DEP-TS-tBuO`), `+1` (`128` records, 3.1% — `61` `DEP-TS-MTBD` and `67` `amine_adduct`).
- **Atom-level formal charges** (from all 4,117 RDKit-sanitized SDFs using zero-arrow organometallic encoding):
  - `0`: 444,258 atoms
  - `+2`: 3,876 atoms (all `Pd`, i.e., every Pd(II) intermediate/TS; `LPd` has 99 Pd(0) at formal charge `0`)
  - `-1`: 8,010 atoms (`C:-1` = 3,876 [aryl-Pd σ-bond], `Br:-1` = 1,431, `N:-1` = 1,385, `Cl:-1` = 703, `O:-1` = 449, `I:-1` = 166)
  - `+1`: 14 atoms (all `N:+1`)
- **Recommendation**: Feed molecular net charge `{-1, 0, +1}` into the existing `condition_nf = 1` channel (re-enabling [`transition1x.py#L142-L150`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L142-L150)) rather than relying on zero-arrow per-atom formal charges (which are a cheminformatics convention that can shift across R/TS/P depending on bond-assignment heuristics).

### 3.3 Heavy-Atom, All-Atom, Molecular Diameter, and 3-Fragment Packed (`3N`) Distributions

| Species (`ts_class`) | Count | Heavy Atoms (min / med / p90 / p95 / max) | All Atoms `N` (min / med / p90 / p95 / max) | Packed `3N` (med / p95 / max) | Diameter Å (med / p95 / max) |
|---|---:|---|---|---|---|
| `L` | 142 | 7 / 30.0 / 42.0 / 46.0 / 54 | 22 / 65.5 / 91.0 / 93.9 / 113 | 196.5 / 281.7 / 339 | 11.96 / 14.48 / 18.58 |
| `LPd` | 99 | 8 / 30.0 / 42.0 / 47.0 / 50 | 23 / 66.0 / 92.2 / 98.1 / 114 | 198.0 / 294.3 / 342 | 11.22 / 14.67 / 16.44 |
| `OA` | 591 | 16 / 45.0 / 63.0 / 68.0 / 82 | 38 / 91.0 / 124.0 / 136.0 / 171 | 273.0 / 408.0 / 513 | 14.58 / 19.97 / 26.52 |
| `amine_adduct` | 526 | 23 / 56.0 / 76.0 / 81.0 / 90 | 56 / 117.0 / 151.0 / 160.8 / 194 | 351.0 / 482.4 / 582 | 16.48 / 21.55 / 26.62 |
| `amido` | 566 | 22 / 56.0 / 76.0 / 80.0 / 93 | 54 / 115.5 / 150.5 / 161.0 / 196 | 346.5 / 483.0 / 588 | 16.23 / 21.80 / 27.95 |
| `OA-TS` | 575 | 16 / 45.0 / 63.0 / 69.0 / 82 | 38 / 91.0 / 124.0 / 137.0 / 171 | 273.0 / 411.0 / 513 | 14.53 / 20.05 / 25.99 |
| `RE-TS` | 542 | 22 / 56.0 / 76.0 / 80.0 / 93 | 54 / 115.5 / 150.0 / 160.9 / 196 | 346.5 / 482.7 / 588 | 16.26 / 21.74 / 28.04 |
| `DEP-TS-MTBD` | 370 | 34 / 66.0 / 87.0 / 91.0 / 101 | 82 / 140.0 / 176.1 / 184.6 / **224** | 420.0 / 553.8 / **672** | 16.89 / 21.76 / 26.29 |
| `DEP-TS-tBuO` | 429 | 28 / 59.0 / 80.0 / 85.0 / 95 | 70 / 127.0 / 164.0 / 172.0 / 208 | 381.0 / 516.0 / 624 | 16.47 / 21.07 / 25.11 |
| `BHE-TS` | 277 | 28 / 57.0 / 76.4 / 80.0 / 93 | 58 / 117.0 / 156.0 / 164.2 / 196 | 351.0 / 492.6 / 588 | 16.19 / 21.86 / 27.81 |
| **All Records** | **4,117** | 7 / 53.0 / 75.0 / 81.0 / 101 | 22 / 110.0 / 151.0 / 164.0 / 224 | 330.0 / 492.0 / 672 | 15.72 / 21.21 / 28.04 |
| **TS Classes Only** | **2,193** | — | 38 / 116.0 / 157.0 / 169.4 / 224 | 348.0 / 508.2 / 672 | — |

**Tail-size exceedances (TS classes, `n = 2,193`)**:
- `N > 60`: **98.45%** (`2,159`) | `N > 100`: **69.81%** (`1,531`) | `N > 120`: **42.36%** (`929`) | `N > 140`: **21.84%** (`479`) | `N > 170`: **4.70%** (`103`) | `N > 200`: **0.36%** (`8`).
- Any architecture that OOMs above `N = 140` drops **22% of all TS records** and **~50% of `DEP-TS-MTBD`**; even a ceiling at `N = 170` drops 103 TS records (primarily bulky `DEP-TS-MTBD` / `DEP-TS-tBuO` complexes).

### 3.4 Observed Organometallic Bond Lengths & Local Neighbor Density

- **Pd–X coordination distances (< 3.5 Å across all 4,117 conformers)**:
  - `Pd–N` (5,230 pairs): min 1.770 Å, p10 2.000 Å, med 2.477 Å
  - `Pd–C` (34,678 pairs): min 1.767 Å, p10 2.052 Å, med 3.093 Å
  - `Pd–Cl` (753 pairs): min 1.912 Å, p10 2.080 Å, **med 2.302 Å**, p90 2.429 Å
  - `Pd–P` (4,277 pairs): min 2.009 Å, p10 2.250 Å, **med 2.343 Å**, p90 2.474 Å
  - `Pd–Br` (1,447 pairs): min 2.024 Å, p10 2.173 Å, **med 2.406 Å**, p90 2.489 Å
  - `Pd–I` (166 pairs): min 2.244 Å, p10 2.380 Å, **med 2.585 Å**, p90 2.654 Å, max 2.783 Å
- **Measured intra-fragment directed neighbor degree across all 4,117 conformers**:
  - `r = 5.0 Å`: mean **29.9**, median **30.2**, p95 **34.9**, max **41.0**
  - `r = 6.0 Å`: mean **43.3**, median **43.6**, p95 **51.5**, max **60.9**
  - `r = 8.0 Å`: mean **70.9**, median **71.8**, p95 **88.5**, max **105.1**
  - `r = 10.0 Å`: mean **90.9**, median **91.7**, p95 **120.1**, max **142.8**

---

## 4. Adaptation Options & Scale/Normalization Mismatch Analysis

### 4.1 Four Concrete Adaptation Strategies

1. **Option A — Checkpoint Transfer + Encoder Row Expansion (Keep `embed_dim = 6`, `in_hidden_channels = 8`)**:
   - Expand `node_nfs = [3 + 12 + 1] * 3 = [16, 16, 16]` (12 one-hot elements with indices `0..4 = H,C,N,O,F` preserved, `5..11 = Si,P,S,Cl,Br,Pd,I`, plus 1 rescaled atomic number feature `z_feat`).
   - Expand only `encoders[0..2]` (`Linear(13 -> 26) -> SiLU -> Linear(26 -> 6)`) and `decoders[0..2]` (`Linear(6 -> 26) -> SiLU -> Linear(26 -> 13)`). Copy pretrained `H, C, N, O` weight columns into `encoders[i].mlp[0].linear.weight[:12, :4]`, copy `encoders[i].mlp[1]` into `[:, :12]` (zero-init the extra 14 hidden channels so the initial forward pass is **functionally identical** to pretrained React-OT on `H, C, N, O`!), and initialize new element columns (`F, Si, P, S, Cl, Br, Pd, I`) with small Kaiming/Xavier or periodic-group-matched priors (e.g., `S` near `O`, `P` near `N`, `Cl/Br/I` near `F`, `Pd` small zero-mean random).
   - **Pros**: Loads **99.991%** (`10,644,939 / 10,645,911`) of pretrained weights verbatim. Fast convergence on organic ligand scaffolds (92% of `bh-pilot` atoms are `H` and `C`!).
   - **Cons**: 6D encoder bottleneck is compact (though 12 elements easily separate in `R^6`); inherits exponential `RBFEmb` (`cutoff=10.0`) unless replaced.

2. **Option B — Checkpoint Transfer + Widened `in_hidden_channels` (e.g., `embed_dim = 16`, `in_hidden_channels = 18`)**:
   - Same as Option A, plus widen `LEFTNet.embedding` (`[196, 8 -> 18]`), `LEFTNet.neighbor_emb.embedding` (`[196, 8 -> 18]`), and `LEFTNet.embedding_out` (`[8 -> 18, 196]`) by copying the first 8 columns verbatim and zero-initializing the 10 new columns (preserving exact initial output).
   - **Pros**: Loads **99.94%** of pretrained weights while eliminating any 6D bottleneck for 12 elements + charge/coordination features.
   - **Cons**: Slightly more checkpoint surgery than Option A (27 modified tensors vs 24).

3. **Option C — Two-Stage Selective Freezing vs. Full Fine-Tuning vs. LoRA**:
   - **Stage 1 Warmup (10–30 epochs)**: Freeze `LEFTNet` backbone (`message_layers`, `gcl_layers`, `update_layers`, `out_pos`), train only expanded `encoders` (and `embedding`/`neighbor_emb` if widened) at `lr = 3e-4–1e-3`. Prevents random gradients from new `Pd/P/Br/I` embeddings from destroying pretrained geometric equivariant filters.
   - **Stage 2 Full Fine-Tuning (differential LR)**: Unfreeze the entire `LEFTNet` backbone with `lr_backbone = 3e-5–1e-4` and `lr_encoders = 3e-4`, cosine decay, EMA `0.999`. **Why full unfreezing is essential**: `bh-pilot` differs from Transition1x not only in elements, but also in **graph sparsity** (moving from dense `9N^2` to sparse radius/kNN changes `GCLMessage` degree statistics) and **organometallic 3D geometry** (`Pd` square-planar/T-shaped/trigonal-bipyramidal coordination, `2.3–2.6 Å` bonds). Freezing the backbone permanently or using tiny LoRA ranks risks underfitting the metal reaction center and sparse message-passing distribution shift.

4. **Option D — Training From Scratch (Expanded Vocab + Sparse Graph + Improved RBF)**:
   - Train 6-layer `LEFTNet` (`10.65M` params, or narrower `hidden_channels=128`, ~`4.6M` params) from random init with 12-element vocab, sparse graph, and linear/Bessel/Gaussian RBF covering `[0.8, 6.0] Å` evenly.
   - **Pros**: Zero distribution-shift baggage from dense-graph Transition1x (`N <= 23`) or exponential `RBFEmb`; clean baseline to test whether Transition1x pretraining actually helps on organometallic Buchwald–Hartwig TSs.
   - **Cons**: `bh-pilot` currently has `~2,193` TS conformers (`~1,650` train TSs once paired R/TS/P triplets are built), which is ~6x smaller than Transition1x (`~9,000` reactions); risk of overfitting bulky ligand torsions without pretraining or heavy `R<->P` / reflection / conformer augmentation.

### 4.2 Critical Scale, Normalization, and Radial-Basis Mismatches

1. **Atomic Number `Z` Scaling (`norm_values` Trap)**:
   - Stock React-OT sets `norm_values = (1.0, 1.0, 1.0)` and feeds raw integer `Z` into `encoders` col 5 (`||w_5|| ≈ 0.85`). Passing `Pd (Z=46)` or `I (Z=53)` multiplies that column by **6.6x** compared to Transition1x's max `Z=8`.
   - **Fix**: Never pass raw unscaled `Z` into a linear layer for transition metals. Either:
     - Scale `charge` inside the encoder input only (e.g., `Z / 10.0` or `log1p(Z)` or `Z / 53.0`), **keeping the dataset's `charge` tensor as integer `Z`**, OR
     - Drop the redundant scalar `Z` column from `encoders` (since 12-element one-hot already uniquely identifies `Z`!) while keeping `charge` as integer `Z` solely for `xh2pmg` RMSD evaluation.
   - **Gotcha**: Do **not** fix this via `Normalizer(norm_values=(1, 1, 53))` without also patching `SBModule.eval_sample_batch` ([`pl_trainer.py#L971-L988`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L971-L988)), because `Normalizer.normalize` mutates `representations` in-place and `xh2pmg` casts `xh[:, -1].long()` directly to atomic numbers!
2. **Exponential `RBFEmb` Starvation on Organometallic Bonds (Measured from Checkpoint)**:
   - Pretrained `RBFEmb(num_rbf=96, cutoff=10.0)` spaces centers uniformly in `exp(-r) in [exp(-10), 1]`, yielding `r_k = -ln(means_k)`:

     | Distance Window (Å) | Chemical Meaning | Pretrained RBF Centers (of 96) |
     |---|---|---:|
     | `[0.0, 0.8)` | Unphysical steric clash | **53 (55.2%)** |
     | `[0.8, 1.6)` | Organic `C–H, C–C, C–N, C–O` bonds | 23 (24.0%) |
     | `[1.6, 2.2)` | `C–Cl/Br`, `Pd–C/N` | 9 (9.4%) |
     | `[2.2, 2.8)` | **`Pd–Cl (2.30), Pd–P (2.34), Pd–Br (2.41), Pd–I (2.59)`** | **5 (5.2%)** |
     | `[2.8, 3.5)` | **Forming/breaking organometallic TS bonds** | **3 (3.1%)** |
     | `[3.5, 5.0)` | Second-shell steric / ligand pocket | 2 (2.1%) |
     | `[5.0, 10.0)` | Long-range nonbonded | **0 (0.0%)** (1 center at `10.0 Å` boundary) |

   - **Two major implications**: (a) Pruning intra-fragment edges beyond `r = 6.0 Å` loses virtually **zero** radial representation in the pretrained checkpoint; (b) For from-scratch arms (or unfrozen fine-tuning arms that re-initialize `radial_emb` + `radial_lin`), switching to linearly spaced Gaussian or Bessel RBFs over `[0.8, 6.0] Å` puts ~10x more resolution on `Pd–X` and TS bond-breaking distances.
3. **Cross-Fragment Edge Ratio in `GCLMessage`**:
   - [`GCLMessage.node_message`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L163-L176) aggregates with `aggregation_method="mean"` over all incident edges (`deg_intra + deg_cross`).
   - In pretrained dense 3-fragment graphs, `deg_cross / (deg_intra + deg_cross) = 2N / (3N - 1) ≈ 66.7%`.
   - With **`aligned` sparse cross-fragment edges** (Kabsch-aligned `R, TS, P` where cross-fragment pairs within radius `r` or `k` nearest neighbors are linked), `deg_cross ≈ 2 * deg_intra` -> **~67% cross-fragment share**, matching the pretrained `GCLMessage` aggregation statistics almost identically!
   - With **`corresp`-only cross-fragment edges** (only same-atom `R_i <-> TS_i <-> P_i`, `deg_cross = 2`), cross-fragment share collapses to **4–6%**, severely diluting R/P conditioning unless a dedicated cross-fragment weighting/residual is added.

---

## 5. 46 GB RTX 5880 Ada VRAM Budget & OOM Cliff Analysis

### 5.1 Analytical Derivation & Empirical Calibration (Measured on RTX 5880 Ada)

Static training memory for the 10.65M-param `LEFTNet` is negligible:
- Weights (fp32): `40.6 MiB` | Gradients (fp32): `40.6 MiB` | AdamW (`amsgrad=True`, 3 states): `121.8 MiB` | Optional EMA copy: `40.6 MiB` -> **~220 MiB total static** (measured `179.5 MiB` without EMA).

**100% of VRAM pressure comes from edge-indexed activations** across the 6 `LEFTNet` layers (`hidden_channels = 196`, `num_radial = 96`):
- Per edge per layer, `GCLMessage` stores `cat([xh_i, xh_j, edgeh])` (`1,076` dims), `edge_mlp` intermediates (`2 × 196`), `att_mlp`, and `edge_out_trans` (`684` dims); `EquiMessage` stores `rbfh` (`588`), `dir_proj` (`2 × 588`), and **3D vector messages `vec` (`3 × 196 = 588` dims)** — roughly `~4,500–5,500` floats/edge/layer × 6 layers + preamble (`frame`, `s2v`, `scalrization1/2`, `edgeweight`) + backward gradients -> **~94,000 floats/edge ≈ 367 KiB/edge (fp32)**!

**Measured per-edge activation slopes on RTX 5880 Ada (45,468.5 MiB PyTorch-usable VRAM, real `reactot-pretrained.ckpt` weights, real `bh-pilot` geometries)**:

| Training / Inference Regime | Measured Alloc Slope | Measured Reserved Slope (~1.12x–1.21x) | Hard Edge Ceiling `E_max` (46 GB GPU) |
|---|---:|---:|---:|
| **Train fp32** (no grad ckpt) | **366–381 KiB / edge** | ~412 KiB / edge | **~114,000 edges** |
| **Train bf16 AMP** (no grad ckpt) | **204–213 KiB / edge** | ~229 KiB / edge | **~204,000 edges** |
| **Train fp32 + per-layer GC** | **222–223 KiB / edge** | ~250 KiB / edge | **~180,000 edges** |
| **Train bf16 AMP + per-layer GC** | **130.5 KiB / edge** | ~158 KiB / edge | **~240,000–255,000 edges** |
| **Inference fp32** (`no_grad`) | **45.5 KiB / edge** | ~51.5 KiB / edge | **~880,000 edges** |
| **Inference bf16** (`no_grad`) | **26.0 KiB / edge** | ~33.5 KiB / edge | **~1,350,000 edges** |

### 5.2 Measured & Calibrated Peak VRAM Table (46 GB RTX 5880 Ada, Training Step)

All numbers below are **directly measured** (`alloc / reserved` MiB) on RTX 5880 Ada using real `bh-pilot` conformers at exact `N = 60, 100, 140, 170, 224` (`3N = 180, 300, 420, 510, 672`), except cells marked `(est)` which use the exact verified linear law `180 MiB + slope × E` (where post-OOM allocator fragmentation affected a single sequential sweep cell). Bold **OOM** marks hard >46,068 MiB cliffs.

#### A. Stock Dense 3-Fragment Packed (`fully_connected`, `E = B × (9N^2 - 3N)`) — **UNVIABLE FOR `bh-pilot`**

| `N` (`3N`) | `E` (`B=1`) | fp32 `B=1` | fp32 `B=2` | fp32 `B=4` | bf16 `B=1` | bf16 `B=2` | bf16 `B=4` | bf16+GC `B=1` | bf16+GC `B=2` |
|---|---:|---|---|---|---|---|---|---|---|
| 60 (180) | 32,220 | 11.4 / 13.1 GiB | 22.7 / 25.6 GiB | **OOM** | 6.5 / 7.4 GiB | 12.7 / 14.3 GiB | 25.3 / 28.2 GiB | 4.3 GiB (est) | 8.4 GiB (est) |
| 100 (300) | 89,700 | 31.5 / 35.4 GiB | **OOM** | **OOM** | 17.6 / 19.7 GiB | **OOM** | **OOM** | 11.4 / 13.7 GiB | 22.5 / 27.2 GiB |
| 140 (420) | 175,980 | **OOM** | **OOM** | **OOM** | 34.3 / 38.2 GiB | **OOM** | **OOM** | 22.1 / 26.7 GiB | **OOM** |
| 170 (510) | 259,590 | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** |
| 224 (672) | 450,912 | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** |

*(For comparison, dense **single-fragment** `E = N(N-1)` at `N=224, B=1` has `E = 49,952` and takes only `17.6 GiB` fp32 / `9.9 GiB` bf16 — proving the **9x edge blowup** comes specifically from dense 3-fragment `(R, TS, P)` packing!)*

#### B. Sparse Aligned 3-Fragment Graphs (`r = 5, 6, 8 Å` and `k = 32` kNN; Preserves 67% Cross-Fragment Ratio)

| Graph Mode | `N` (`3N`) | `E` (`B=1`) | fp32 `B=1` | fp32 `B=2` | fp32 `B=4` | bf16 `B=1` | bf16 `B=2` | bf16 `B=4` | bf16 `B=8` |
|---|---|---:|---|---|---|---|---|---|---|
| `radius 5 Å (aligned)` | 60 (180) | 14,956 | 5.5 GiB | 10.8 GiB | 21.3 GiB | 3.1 GiB | 6.1 GiB | 12.0 GiB | 24.0 GiB (est) |
| `radius 5 Å (aligned)` | 100 (300) | 25,466 | 9.2 GiB | 18.2 GiB | 36.2 GiB (est) | 5.2 GiB | 10.2 GiB | 20.2 GiB | 40.2 / 41.1 GiB |
| `radius 5 Å (aligned)` | 140 (420) | 35,474 | 12.7 GiB | 25.3 GiB (est) | **OOM** | 7.2 GiB | 14.2 GiB | 28.4 GiB (est) | **OOM** |
| `radius 5 Å (aligned)` | 170 (510) | 52,630 | 18.7 GiB | 37.2 / 41.8 GiB | **OOM** | 10.5 GiB | 21.0 GiB (est) | **OOM** | **OOM** |
| `radius 5 Å (aligned)` | 224 (672) | 74,228 | 26.3 GiB | **OOM** | **OOM** | 14.7 GiB | 29.4 GiB (est) | **OOM** | **OOM** |
| `radius 6 Å (aligned)` | 60 (180) | 20,712 | 7.5 GiB | 14.7 GiB | 29.5 GiB (est) | 4.3 GiB | 8.4 GiB (est) | 16.6 GiB (est) | 33.1 GiB (est) |
| `radius 6 Å (aligned)` | 100 (300) | 37,428 | 13.3 GiB | 26.5 GiB | **OOM** | 7.5 GiB (est) | 14.9 GiB (est) | 29.7 GiB (est) | **OOM** |
| `radius 6 Å (aligned)` | 140 (420) | 51,944 | 18.6 GiB (est) | 37.0 GiB (est) | **OOM** | 10.3 / 11.6 GiB | 20.6 GiB (est) | **OOM** | **OOM** |
| `radius 6 Å (aligned)` | 170 (510) | 78,164 | 27.9 GiB (est) | **OOM** | **OOM** | 15.6 GiB (est) | 31.0 GiB (est) | **OOM** | **OOM** |
| `radius 6 Å (aligned)` | 224 (672) | 111,062 | 39.6 GiB (est, cliff) | **OOM** | **OOM** | 22.1 GiB (est) | **OOM** | **OOM** | **OOM** |
| `radius 8 Å (aligned)` | 60 (180) | 29,006 | 10.5 GiB (est) | 20.8 GiB (est) | **OOM** | 5.9 GiB | 11.5 GiB | 22.8 GiB | **OOM** |
| `radius 8 Å (aligned)` | 100 (300) | 63,210 | 22.6 GiB (est) | **OOM** | **OOM** | 12.5 GiB | 24.9 GiB (est) | **OOM** | **OOM** |
| `radius 8 Å (aligned)` | 140 (420) | 92,624 | 33.1 GiB (est) | **OOM** | **OOM** | 18.2 GiB | 36.2 GiB (est) | **OOM** | **OOM** |
| `radius 8 Å (aligned)` | 170 (510) | 135,390 | **OOM** | **OOM** | **OOM** | 26.5 / 29.7 GiB | **OOM** | **OOM** | **OOM** |
| `radius 8 Å (aligned)` | 224 (672) | 196,402 | **OOM** | **OOM** | **OOM** | 38.4 GiB (est, cliff) | **OOM** | **OOM** | **OOM** |
| `knn 32 (aligned)` | 60 (180) | 17,280 | 6.3 GiB | 12.5 GiB (est) | 24.6 GiB | 3.6 GiB | 7.0 GiB (est) | 13.8 GiB | 27.3 / 30.4 GiB |
| `knn 32 (aligned)` | 100 (300) | 28,800 | 10.3 GiB | 20.5 GiB (est) | 40.7 / 41.6 GiB | 5.8 GiB | 11.5 GiB (est) | 22.8 GiB | **OOM** |
| `knn 32 (aligned)` | 140 (420) | 40,320 | 14.4 GiB | 28.6 GiB (est) | **OOM** | 8.1 GiB | 16.0 GiB (est) | 31.8 / 35.3 GiB | **OOM** |
| `knn 32 (aligned)` | 170 (510) | 48,960 | 17.4 GiB | 34.7 GiB (est) | **OOM** | 9.8 GiB | 19.4 GiB (est) | 38.6 GiB (est, cliff) | **OOM** |
| `knn 32 (aligned)` | 224 (672) | 64,512 | 23.0 GiB (est) | **OOM** | **OOM** | 12.8 / 14.4 GiB | 25.5 GiB (est) | **OOM** | **OOM** |

#### C. Minimal Cross-Fragment Correspondence (`radius 6 Å + 6N corresp` & `knn 32 + 6N corresp`)

| Graph Mode | `N` (`3N`) | `E` (`B=1`) | fp32 `B=1` | fp32 `B=4` | bf16 `B=1` | bf16 `B=4` | bf16 `B=8` |
|---|---|---:|---|---|---|---|---|
| `radius 6 Å (corresp)` | 100 (300) | 12,884 | 4.8 GiB | 18.7 GiB | 2.8 GiB | 10.5 GiB | 20.8 / 23.3 GiB |
| `radius 6 Å (corresp)` | 170 (510) | 26,754 | 9.7 GiB | 38.4 / 39.1 GiB | 5.5 GiB | 21.4 / 23.9 GiB | **OOM** |
| `radius 6 Å (corresp)` | 224 (672) | 37,938 | 13.7 GiB | **OOM** | 7.7 GiB | 30.3 / 33.7 GiB | **OOM** |
| `knn 32 (corresp)` | 100 (300) | 10,200 | 3.9 GiB | 15.0 GiB | 2.3 GiB | 8.4 GiB | 16.7 / 18.5 GiB |
| `knn 32 (corresp)` | 170 (510) | 17,340 | 6.5 GiB | 25.3 / 28.3 GiB | 3.7 GiB | 14.2 / 15.8 GiB | 28.2 / 31.2 GiB |
| `knn 32 (corresp)` | 224 (672) | 22,848 | 8.5 GiB | 33.3 / 37.5 GiB | 4.8 GiB | 18.6 / 20.7 GiB | 37.0 / 41.1 GiB |

#### D. Inference (`torch.no_grad()`) Headroom — Dense 3-Fragment Fits Up to `N = 224, B = 1`

Measured on RTX 5880 Ada: `dense_3frag` inference fits at `B = 1` across the entire dataset (`N = 224, E = 450,912`: `20.1 / 22.7 GiB` in fp32, `11.6 / 14.9 GiB` in bf16; `N = 170, B = 4` fits in bf16 at `26.4 / 34.1 GiB`, OOMs in fp32). However, **training and inference must use the same graph topology** (`radius` or `knn`) to avoid train/test distribution mismatch.

### 5.3 Explicit OOM Cliffs & Practical Batching Policy

1. **Cliff 1 — Dense `fp32`**: Hard OOM above `E ≈ 114k` (`N ≈ 112` at `B = 1`). Excludes ~50% of `bh-pilot` TS records. **Do not use.**
2. **Cliff 2 — Dense `bf16` (even with gradient checkpointing)**: Hard OOM above `E ≈ 204k` (`N ≈ 150` at `B = 1`) without GC, and OOM at `N = 170, B = 1` (`E = 260k`) even with per-layer GC. Excludes the largest `DEP-TS-MTBD`/`DEP-TS-tBuO`/`RE-TS` complexes. **Do not use.**
3. **Cliff 3 — `radius 8 Å (aligned)`**: At `N = 224`, `E = 196k` sits right on the `bf16` `B = 1` cliff (`~38.4 GiB` alloc, `~44 GiB` reserved) and OOMs in `fp32` above `N ≈ 155`. **Too tight without GC.**
4. **Safe Operating Sweet Spot**:
   - **Recommended primary graph**: **`knn 32 (aligned)`** (`E = 288 N`, deterministic linear scaling independent of steric crowding!) or **`radius 6 Å (aligned)`** (`E ≈ 340–495 N`, physically motivated cutoff capturing 100% of active pretrained RBF support).
   - **Recommended precision & batching**: **`bf16` AMP** + **edge-budgeted `DynamicBatchSampler`** (replace `mode="node^2"` with **`mode="edge"`** capped at **`E_max = 150,000` directed edges** without GC, or `E_max = 220,000` with per-layer GC) + **gradient accumulation** to maintain constant effective batch size (`B_eff = 16–32`).
   - Under `knn 32 (aligned)` + `bf16` + `E_max = 150,000`: typical `N = 116` TS complexes pack **`B = 4` per step** (~`27 GiB`), `N = 170` packs **`B = 3`** (~`29 GiB`), and max `N = 224` packs **`B = 2`** (~`26 GiB`) — **100% dataset coverage with >15 GiB safety headroom** and **~350–500 ms/step**!
   - **Bonus speed fix**: Replace `LEFTNet.assemble_nodemask`'s Python loop ([`leftnet.py#L706-L719`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L706-L719)) with vectorized `3 * combined_mask + n_frag_switch`, eliminating thousands of per-step GPU–CPU syncs.

---

## 6. Recommended Training-Arm Matrix for Wave 2 HITL Grilling

All arms share: 12-element vocabulary (`H, C, N, O, F, Si, P, S, Cl, Br, Pd, I`), net molecular charge in `condition_nf = 1`, `bf16` AMP on 1x RTX 5880 Ada, edge-budgeted sampler (`E_max = 150,000`, `B_eff = 16` via grad accumulation), `R <-> P` symmetry augmentation, and stratified validation RMSD across all 10 species classes + rare elements (`I`, `Si`, anionic/cationic TSs).

| Arm | Init & Vocab Adaptation | Graph Topology | RBF Basis | Freezing / LR Schedule | Purpose & Decision Signal |
|---|---|---|---|---|---|
| **Arm 0 (Anchor)** | Pretrained `reactot-pretrained.ckpt` + Option A (`embed_dim=6`, `Z` dropped or scaled `Z/10`) | `knn 32 (aligned)` (`E = 288 N`) | Pretrained `RBFEmb` (`cutoff=10.0`) | Stage 1 (15 ep): freeze backbone, train `encoders` (`3e-4`). Stage 2: full FT (`backbone 5e-5`, `encoders 3e-4`) | Lowest-risk transfer baseline preserving 99.991% of pretrained weights and 67% cross-frag `GCLMessage` ratio |
| **Arm 1 (Radius Cutoff)** | Same as Arm 0 | `radius 6 Å (aligned)` (`E ≈ 350–500 N`) | Pretrained `RBFEmb` (`cutoff=10.0`) | Same as Arm 0 | Tests physical distance cutoff vs fixed-degree kNN on dense vs open catalytic pockets |
| **Arm 2 (Widened + New RBF)** | Pretrained `reactot-pretrained.ckpt` + Option B (`embed_dim=16`, `in_hidden_channels=18`) | Winner of Arm 0 vs Arm 1 | Re-initialized linear Gaussian/Bessel RBF on `[0.8, 6.0] Å` (`num_rbf=96`) | Stage 1 (20 ep): train `encoders + embedding + neighbor_emb + radial_lin`. Stage 2: full FT (`5e-5`) | Directly tests whether fixing `RBFEmb` starvation in `[2.2, 3.5] Å` improves Pd–X & forming-bond TS accuracy |
| **Arm 3 (From Scratch)** | Random init (`10.65M` `LEFTNet`, `embed_dim=16`, 12-elem) | Winner of Arm 0 vs Arm 1 | Linear Gaussian/Bessel RBF on `[0.8, 6.0] Å` | Full training (`lr = 2e-4`, cosine decay, EMA `0.999`) | Clean control: quantifies actual transfer gain (if any) of organic TS1x pretraining vs organometallic scratch training |
| **Arm 4 (Compact Cross-Frag Ablation — Optional)** | Same as Arm 0 | `knn 32 (corresp)` (`E = 102 N`) + learned cross-frag edge gate | Same as Arm 0 | Same as Arm 0 | Only run if throughput (`3x` faster) or `B = 8` is needed; tests whether `6N` correspondence edges suffice vs `aligned` cross-edges |

**Wave 2 Grilling Questions to Resolve Before Launching Training**:
1. **Paired `(R, TS, P)` availability**: In `bh-pilot`, `paired_graph_id` is currently populated only on `amido`/`amine_adduct` (`1,092` records), while TS classes (`OA-TS, RE-TS, DEP-TS-*, BHE-TS`) require paired R/P endpoint construction (tracked separately in the paired-RTP research stream). Confirm whether Wave 2 runs on the newly constructed paired `(R, TS, P)` triplets and whether `L`/`LPd` minima are excluded from `R+P->TS` training.
2. **Vocabulary future-proofing**: Lock to exact 12 observed elements (`H,C,N,O,F,Si,P,S,Cl,Br,Pd,I`) or reserve a 13th `B` slot now for upcoming cross-coupling campaigns?
3. **Evaluation gating**: Should checkpoint selection monitor mean/median heavy-atom RMSD + reaction-center (Pd + `reactive_atom_indexes`) RMSD rather than global all-atom `val_ep_scaled_err` (which is dominated by >50% peripheral ligand H atoms)?

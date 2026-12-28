# Paired `(R, TS, P)` Schema Research for Buchwald–Hartwig (`bh-pilot`) in `React-OT` & `OAReactDiff`

- **Issue**: [#3](https://github.com/BloomDlwlrma/React-OT/issues/3) (Map: [#1](https://github.com/BloomDlwlrma/React-OT/issues/1))
- **Audited `React-OT` base commit (`origin/main`)**: [`6dfccd0112cf6b504da80ad2516ff8e5ab8bade1`](https://github.com/BloomDlwlrma/React-OT/tree/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1)
- **Audited `OAReactDiff` commit (`main`)**: [`543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9`](https://github.com/BloomDlwlrma/OAReactDiff/tree/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9)
- **Audited `conformer-search` references**: `main` (`b6d63ee`), `origin/feat/notebooks-bh-validation`, `origin/research/cheminfor-seeding-bases-topology`
- **Audited dataset snapshot**: `$BH_PILOT_DIR` (schema `bh_conformer.units_dataset.v1`, 4,117 cleaned records across 146 ligands on a single-GPU Linux training host)

---

## 1. Executive Summary & Pairing Verdict

1. **Direct double-ended `(R, TS, P)` construction from `$BH_PILOT_DIR` is currently blocked for 5 of 5 TS classes.**
   - `$BH_PILOT_DIR` contains **4,117** single-state records: **1,924** minima (`L`, `LPd`, `OA`, `amine_adduct`, `amido`) and **2,193** transition-state seeds (`OA-TS`, `RE-TS`, `DEP-TS-MTBD`, `DEP-TS-tBuO`, `BHE-TS`), with **0** UMA-converged structures (`n_uma_converged = 0`, all `opt_conv_tier ∈ {sampling_only_xtb_md, sampling_only_xtb_steered_md}`).
   - Every TS class is anchored to **at most one** minimum side (`OA`, `amido`, or `amine_adduct`). Specifically, **1,358** unimolecular TS records (`559 OA-TS`, `532 RE-TS`, `267 BHE-TS`) share exact stoichiometry, charge, and 1:1 atom ordering with their same-`graph_id` minimum, while **733** bimolecular deprotonation TS records (`344 DEP-TS-MTBD`, `389 DEP-TS-tBuO`) match their same-`graph_id` `amine_adduct` host on atoms `0..N_host-1` plus a fixed 26-atom (`MTBD`) or 14-atom (`tBuO-`) tail.
   - The **opposite reaction endpoint** is absent in 3D across all 5 TS classes: `$BH_PILOT_DIR` (and sibling work directories) contain **zero** 3D geometries for free aryl halides (`ArX`), C–N coupled products (`Ar-NR2`), $\beta$-hydride elimination products (`LPd(H)(Ar)` / `imine`), protonated bases (`[MTBD-H]+`, `tBuOH`), or dissociated halide counterions (`X-`). Only isolated neutral `MTBD` (26 atoms) and anionic `tBuO-` (14 atoms) templates exist in sibling calibration artifacts.
2. **Three architectural mismatches prevent feeding `bh-pilot` directly into unmodified `React-OT` or `OAReactDiff`:**
   - **Element & charge vocabulary**: `bh-pilot` spans **12 elements** (`H, C, N, O, F, Si, P, S, Cl, Br, I, Pd`) and formal charges `{-1, 0, +1}`. Both repos default to 5-element Transition1x `ATOM_MAPPING = {1, 6, 7, 8, 9}`, causing **2,193 / 2,193 (100%)** of BH TS records to fail encoding; `OAReactDiff` additionally hardcodes `z_t[:, : 3 + 5 + 1]` in `EnVariationalDiffusion`.
   - **Atom-order & SE(3) registration**: `React-OT`'s optimal-transport Schrödinger Bridge (`EnSB`, `mapping="R+P->TS"`, `mapping_initial="RP"`) computes `x1 = (r_pos + p_pos) / 2` elementwise and evaluates RMSD with `same_order=True`. It therefore requires **strict 1:1 atom-index identity AND rigid Kabsch co-registration** of `(R, TS, P)`. By contrast, `OAReactDiff` (`object_aware=True` `LEFTNet`) is invariant to independent per-fragment SE(3) transforms and evaluates `batch_rmsd` with permutation search (`same_order=False`).
   - **System size & quadratic edge scaling**: BH TS records contain **38–224 atoms** (median **116**, p90 **157**; **2,184 / 2,193 = 99.6%** exceed `run_model.py`'s 50-atom warning). Concatenating `(R, TS, P)` yields up to **672 nodes** and **451,584** fully-connected edges per reaction. `React-OT`'s `DynamicBatchSampler` default (`max_num=2800`, `mode="node^2"`, $\sqrt{2800} \approx 52.9$) is exceeded by **2,182 / 2,193 (99.5%)** of BH TS records.
3. **Recommended path**: Adopt one canonical shared **`bh_rtp.v1`** schema (Parquet metadata + sharded compressed `.npz`/HDF5 geometry store + SHA-256 manifest, keeping all blobs `<100 MiB` or in Git LFS), generate missing opposite endpoints via **TS-centric bidirectional relaxation** along `active_bond_stretch_vector` on `UMA-S-1.1 + AnySolv` (preserving 100% atom balance and 1:1 atom indexing across `(R, TS, P)`), and expose thin dataset adapters for both `React-OT` (`SBModule`) and `OAReactDiff` (`DDPMModule`).

---

## 2. Primary-Source `React-OT` Audit

All line links below reference `BloomDlwlrma/React-OT` at `origin/main` (`6dfccd0112cf6b504da80ad2516ff8e5ab8bade1`).

### 2.1 Package Layout & Bundled `oa_reactdiff/` Status

- The repository contains `oa_reactdiff/_version.py` (`__version__ = "0.0.1"`, [link](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/oa_reactdiff/_version.py#L1-L1)) and stale `oa_reactdiff.egg-info/` metadata only; **there are no runtime modules under `oa_reactdiff/`**.
- All active code resides under `reactot/`, which is a renamed and extended fork of `OAReactDiff/oa_reactdiff/` adding Schrödinger Bridge training/sampling (`en_sb.py`, `SBModule`, `train_rpsb_ts1x.py`), dynamic batching (`sampler.py`), inference helpers (`pre_process.py`, `run_model.py`, `service_ot.py`), zeolite/LMDB loaders (`zeolite.py`, `ff_lmdb.py`), and potential/force modules (`dynamics/potential.py`, `trainer/potential_module.py`).

### 2.2 Raw Dataset Schema & Loader Contract (`BaseDataset` / `ProcessedTS1x`)

| Layer | Exact Keys / Fields | Shapes & Dtypes | Source |
| :--- | :--- | :--- | :--- |
| **Raw `.pkl` / `.npz` input** | Top-level dict with `"reactant"`, `"transition_state"`, `"product"` sub-dicts; `"single_fragment"` (0/1 list); optional `"use_ind"`, `"type"`, `"target"`, `"rmsd"`, `<ediff>["ediff"]`, `<ts_guess>`, `"charge"` (disabled) | Each fragment sub-dict holds `"num_atoms": List[int]`, `"charges": List[List[int]]` (**atomic numbers $Z$**, not formal charges!), `"positions"` (or custom `position_key`, e.g. `"xtb_positions"`): `List[Array[N_i, 3]]` | [base_dataset.py#L22-L35](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L22-L35), [transition1x.py#L51-L158](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L51-L158) |
| **Per-sample dict (`__getitem__`)** | For each fragment `idx ∈ {0, 1, 2}` (`0=R`, `1=TS`, `2=P`): `size_{idx}`, `pos_{idx}`, `one_hot_{idx}`, `charge_{idx}`, `mask_{idx}`; plus `condition` and optional `target`, `rmsd`, `ediff`, `ts_guess` | `size_{i}`: scalar `int64`; `pos_{i}`: `(N_i, 3)` `float32`; `one_hot_{i}`: `(N_i, n_element)` `int64`; `charge_{i}`: `(N_i, 1)` or `(N_i, 2)` `int64`; `mask_{i}`: `(N_i,)` `int64` zeros; `condition`: `(1, 1)` `int64` zeros | [base_dataset.py#L121-L190](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L121-L190), [transition1x.py#L118-L158](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L118-L158) |
| **Collated batch (`collate_fn`)** | Returns `(representations, condition)` if only `"condition"` is in `res`, else `(representations, res_dict)` where `representations` is `List[Dict]` of length `n_fragment` | Per fragment dict `representations[i]`: `"size"` `(B,)`, `"pos"` `(ΣN, 3)`, `"one_hot"` `(ΣN, E)`, `"charge"` `(ΣN, 1|2)`, `"mask"` `(ΣN,)` with batch index `0..B-1`; `condition`: `(B, 1)` | [base_dataset.py#L50-L85](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L50-L85) |
| **Concatenated node tensor `xh`** | Ordered strictly by `FEATURE_MAPPING = ["pos", "one_hot", "charge"]` | Per fragment: `(ΣN, 3 + E + C)` where `node_nfs[i] = 3 + E + C` (default `[9, 9, 9]` for `E=5, C=1`) | [_normalizer.py#L6](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/_normalizer.py#L6), [en_sb.py#L294-L300](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L294-L300) |

**Key subtle detail in `ProcessedTS1x`:**
- `charge_{idx}` stores **atomic numbers $Z$** (not formal charges), repeated alongside `one_hot_{idx}`. If `append_frag=True`, a second integer column (`0` for `R`/`P`, `1` for `TS`) is concatenated ([base_dataset.py#L156-L180](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L156-L180)).
- Molecular total-charge conditioning in `ProcessedTS1x` is **explicitly disabled behind `if False:`** ([transition1x.py#L144-L158](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L144-L158)); `condition` is always filled with zeros of shape `(1, 1)`.
- `swapping_react_prod=True` duplicates every sample with `reactant <-> product` swapped while keeping `transition_state` fixed ([transition1x.py#L7-L11](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L7-L11), [L83-L90](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L83-L90)).
- `reflection=True` mirrors `z -> -z` only for `position_key` (and forces), note: when `position_key != "positions"`, `transition_state` still loads `"positions"` while `reactant`/`product` load `position_key` ([transition1x.py#L91-L98](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L91-L98), [L121-L127](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L121-L127)).

### 2.3 Fragment Masking, Graph Construction, and SE(3) / Center-of-Mass Rules

1. **Fragment indexing**: `fragment_names = ["R", "TS", "P"]` ([train_rpsb_ts1x.py#L106](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L106)). Each fragment has its own `MLP` encoder and decoder in `BaseDynamics.build_encoders_decoders` unless `enforce_same_encoding` shares weights ([_base.py#L78-L115](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/_base.py#L78-L115)).
2. **Dense multi-fragment graph**:
   - `combined_mask = torch.cat([repre["mask"] for repre in representations])` assigns each node its batch sample index `0..B-1`.
   - `get_edges_index(combined_mask, remove_self_edge=True)` creates a **complete directed graph within every reaction sample across all 3 fragments** — i.e., $(3N)^2 - 3N$ edges per reaction ([_graph_tools.py#L9-L36](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/_graph_tools.py#L9-L36)).
   - `n_frag_switch = get_n_frag_switch(fragments_nodes)` labels every node `0` (R), `1` (TS), or `2` (P) ([_graph_tools.py#L61-L81](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/_graph_tools.py#L61-L81)).
   - `subgraph_mask = get_subgraph_mask(edge_index, n_frag_switch)` is `1` for intra-fragment edges and `0` for inter-fragment edges ([_graph_tools.py#L39-L58](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/_graph_tools.py#L39-L58)).
3. **Object-aware SE(3) equivariance in `LEFTNet`**:
   - With `object_aware=True` (default in both repos), `all_edge_masks = (dist < cutoff) * subgraph_mask` zeroes geometric distances/vectors/radial embeddings on cross-fragment edges (`subgraph_mask == 0`), while `GCLMessage` still exchanges scalar features across fragments ([leftnet.py#L728-L802](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L728-L802)).
   - **Important scaling note**: `LEFTNet.assemble_nodemask` loops in Python over `range(pos.size(0))` (`O(3N)` loop with `torch.where`), and `cutoff=10.0 Å` is smaller than the full diameter of large BH complexes (>15–20 Å), which can split a single fragment into disconnected components inside `assemble_nodemask` if any peripheral ligand/base atom exceeds 10 Å from all others ([leftnet.py#L701-L713](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L701-L713), [L749-L761](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L749-L761)).
4. **Center-of-mass (COM) & rigid alignment rules**:
   - `BaseDataset.process_molecules(..., center=True)` subtracts the unweighted coordinate mean per fragment ([base_dataset.py#L186-L190](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L186-L190)).
   - `EGNNDynamics.forward` projects predicted velocities `vel` to zero-mean per fragment and zeroes outputs for `fixed_idx` (`[0, 2]` in `train_rpsb_ts1x.py`) ([egnn_dynamics.py#L204-L224](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/egnn_dynamics.py#L204-L224)).
   - Inference (`pre_process.py`) translates `R` to zero mean and rigidly Kabsch-aligns `P` onto `R` (`KabschMatcher(mol1_opt).fit(mol2)`), assuming identical atom order ([pre_process.py#L31-L53](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/pre_process.py#L31-L53)).

### 2.4 OT Schrödinger Bridge Pairing & Atom-Mapping Invariants (`EnSB`)

In [`reactot/diffusion/en_sb.py`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L84-L209):

| `mapping` | Target `x0` | Prior `x1` (`mapping_initial`) | Conditioned fragments | Atom-order & alignment requirement |
| :--- | :--- | :--- | :--- | :--- |
| **`R+P->TS`** (default, `idx=1`) | `t_pos` (`representations[1]`) | `RP`: `(r_pos + p_pos) / 2`; `GUESS`: `conditions["ts_guess"]` (e.g. IDPP via `_utils.idpp_guess`); `R`: `r_pos`; `P`: `p_pos`; `Gaussian`; `Zeros` | `R` (idx 0) and `P` (idx 2) held fixed in `xh_t` | **STRICT 1:1 atom-index identity + co-aligned frames across `R`, `TS`, `P`**, because `q_sample` forms `xt = mu_x0 * x0 + mu_x1 * x1` ([en_sb.py#L223-L239](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L223-L239)) |
| **`R->P`** (`idx=2`) | `p_pos` | `r_pos` | `R` (note: `sample_batch` still unpacks `representations[0..2]`!) | Strict 1:1 atom-index identity + aligned `R`, `P` |
| **`R+TS->P`** (`idx=2`) | `p_pos` | `RTS`: `2*t_pos - r_pos`, `TS`, `R`, `GUESS` | `R`, `TS` | Strict 1:1 atom-index identity + aligned `R`, `TS`, `P` |
| **`TS+P->R`** (`idx=0`) | `r_pos` | `TSP`: `2*t_pos - p_pos`, `TS`, `P`, `GUESS` | `TS`, `P` | Strict 1:1 atom-index identity + aligned `R`, `TS`, `P` |

**Critical invariant**: Unlike `OAReactDiff`'s pure noise prior (`Gaussian`), `EnSB` with `mapping_initial="RP"` directly averages `r_pos[k]` and `p_pos[k]` and interpolates linearly toward `t_pos[k]`. Any atom-index permutation OR relative rotation between `R`, `TS`, and `P` collapses the interpolated midpoint `x1` into unphysical overlapping atoms and corrupts the supervised vector field `(xt - x0) / std_fwd`.

### 2.5 Hardcoded Transition1x / 3-Fragment / Size / Element Assumptions

1. **Hardcoded filenames in `pl_trainer.py`**: `DDPMModule.setup` and `SBModule.setup` hardcode `train_rpsb_all.pkl`, `valid_rpsb_all.pkl`, and `test.pkl` ([pl_trainer.py#L166-L185](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L166-L185), [L871-L928](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L871-L928)).
2. **Hardcoded 3-fragment unpacking**: `EnSB.sample_batch` unconditionally indexes `representations[0]`, `representations[1]`, `representations[2]` even when `mapping == "R->P"` ([en_sb.py#L103-L105](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L103-L105)); `ProcessedTS1x` sets `self.n_fragments = pad_fragments + 3` ([transition1x.py#L104](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L104)).
3. **Hardcoded 5-element vocabulary (`H, C, N, O, F`)**:
   - `ATOM_MAPPING = {1:0, 6:1, 7:2, 8:3, 9:4}` in [datasets_config.py#L1-L7](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/datasets_config.py#L1-L7) (`SAM_CHARGED_ATOM_MAPPING` adds `Li, Mg, P, S, Cl`, still missing `Br, I, Pd, Si`).
   - `node_nfs = [9] * 3` (`3 pos + 5 one_hot + 1 charge`) in [train_rpsb_ts1x.py#L103](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L103).
   - `run_model.py` hardcodes `allowed_atom_types = {'C', 'H', 'O', 'N'}`, 4-element `onehot_convert`, `C2A` for `{H,C,N,O,F}`, and warns on `atom_count > 50` ([run_model.py#L12-L49](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/run_model.py#L12-L49), [L197-L212](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/run_model.py#L197-L212)).
   - `sampling_tools.py` `write_single_xyz` `C2A` omits `Br (35)`, `I (53)`, and `Pd (46)` ([sampling_tools.py#L112-L147](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/sampling_tools.py#L112-L147)); `bond_analyze.py` omits `Pd` entirely ([bond_analyze.py#L5-L34](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/bond_analyze.py#L5-L34)).
4. **Hardcoded `DynamicBatchSampler` node² budget**: `train_rpsb_ts1x.py` sets `max_num=2800, mode="node^2"` ([train_rpsb_ts1x.py#L92-L98](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L92-L98)), and `sampler.py` hardcodes `self.batch_size = self.max_num // 400` ([sampler.py#L93-L95](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/sampler.py#L93-L95)) and `val_loader_no_swap` hardcodes `max_batch=100` ([pl_trainer.py#L909](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L909)).
5. **Hardcoded `single_frag_only` / `use_by_ind` filters**: `ProcessedTS1x` expects `raw_dataset["single_fragment"]` to exist even when `single_frag_only=False` ([transition1x.py#L57-L74](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L57-L74)), and `use_by_ind=True` reads `raw_dataset["use_ind"]`.

---

## 3. Cross-Repo Comparison

### 3.1 `React-OT` (`reactot/`) vs `OAReactDiff` (`oa_reactdiff/`)

Comparing `React-OT` (`6dfccd0`) against `OAReactDiff` (`543aaa8`), the two codebases share the same lineage, `BaseDataset`/`ProcessedTS1x` dict contract, `FEATURE_MAPPING = ["pos", "one_hot", "charge"]`, `EGNNDynamics`, and `LEFTNet` backbone, **but diverge in 9 exact places that directly affect sharing ONE `(R, TS, P)` schema**:

| Component | `React-OT` (`reactot/`) | `OAReactDiff` (`oa_reactdiff/`) | Impact on Shared `(R, TS, P)` Schema |
| :--- | :--- | :--- | :--- |
| **Element vocab parameterization** | `BaseDataset.__init__` accepts `atom_mapping` (`self.n_element = len(atom_mapping)`) ([base_dataset.py#L20-L43](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L20-L43)) | Hardcoded module-level `ATOM_MAPPING` & `n_element = 5` ([base_dataset.py#L8-L16](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/base_dataset.py#L8-L16)) | Both repos must read a shared 12-element `BH_ATOM_MAPPING` (or pass `atom_mapping` explicitly); `OAReactDiff` needs `BaseDataset` updated to remove global `n_element = 5`. |
| **Hardcoded feature slice in `EnVariationalDiffusion`** | `z_t = [_z_t[:, : self.node_nfs[0]] ...]` ([en_diffusion.py#L386](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_diffusion.py#L386)) | Hardcoded `z_t = [_z_t[:, : 3 + 5 + 1] ...]` ([en_diffusion.py#L365](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/diffusion/en_diffusion.py#L365)) | **Blocker in `OAReactDiff`** for any `n_element != 5`: truncates `one_hot` and `charge` during `log_pxh_given_z0_without_constants`. Must patch to `self.node_nfs[ii]`. |
| **Dataset flags & `collate_fn` keys** | Adds `multi_frag_only`, `only_rp`, `ts_guess`, `react_type`; `collate_fn` handles `"ts_guess"` ([base_dataset.py#L62-L81](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L62-L81), [transition1x.py#L29-L143](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L29-L143)) | Only `single_frag_only`, `only_ts`, `confidence_model`, `ediff`; `collate_fn` handles `["condition", "target", "rmsd", "ediff"]` ([base_dataset.py#L64-L85](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/base_dataset.py#L64-L85)) | Shared schema should keep `ts_guess` optional (ignored by `OAReactDiff` DDPM) and provide `single_fragment` + `use_ind` for backward compatibility. |
| **Generative objective & prior** | `EnSB` / `SBModule` (OT Schrödinger Bridge from `(r_pos+p_pos)/2` or `ts_guess` to `t_pos`) + `DDPMModule` ([en_sb.py](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L31-L210)) | `EnVariationalDiffusion` / `DDPMModule` only (joint `(R, TS, P)` DDPM + RePaint inpainting with `frag_fixed=[0,2]`) ([en_diffusion.py](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/diffusion/en_diffusion.py#L21-L55)) | Shared dataset MUST satisfy the **stricter** `React-OT` invariant (1:1 atom-indexed, Kabsch-aligned `R, TS, P`), which is automatically valid for `OAReactDiff`. |
| **Split filenames in `pl_trainer.py`** | `train_rpsb_all.pkl`, `valid_rpsb_all.pkl`, `test.pkl` ([pl_trainer.py#L882-L928](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L882-L928)) | `train_addprop.pkl`, `valid_addprop.pkl`, `test.pkl` ([pl_trainer.py#L156-L170](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L156-L170)) | Both trainers should consume a dedicated `process_type="BHRTP"` adapter reading a canonical split directory rather than overloading `TS1x` `.pkl` filenames. |
| **Dynamic batching** | `DynamicBatchSampler` (`mode="node"` or `"node^2"`) ([sampler.py](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/sampler.py#L11-L142)) | Fixed `bz` only ([pl_trainer.py#L173-L199](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L173-L199)) | Required in both repos for BH because `n_atoms` varies 5.9× (`38..224`, $N^2$ varies 34.7×). |
| **RMSD evaluation & atom ordering** | `pymatgen_rmsd(..., same_order=True)` default + `batch_rmsd_sb` ([rmsd.py#L49-L129](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L49-L129)) | `pymatgen_rmsd(..., same_order=False)` (calls `BruteForce`/`Genetic`/`HungarianOrderMatcher`) ([rmsd.py#L54-L100](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/analyze/rmsd.py#L54-L100)) | Permutation matching explodes on 100–224-atom BH complexes; `same_order=True` (with explicit atom mapping) is essential for both repos. |
| **`EGNNDynamics` & `LEFTNet`** | Adds `fixed_idx` zeroing, `pbc` / `distance_vectors`, `force_element_known`, `ff` output head ([egnn_dynamics.py#L30-L224](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/egnn_dynamics.py#L30-L224)) | No `fixed_idx` zeroing in dynamics (only in `EnVariationalDiffusion.sample_combined_position_feature_noise`), no `pbc` ([egnn_dynamics.py#L14-L170](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dynamics/egnn_dynamics.py#L14-L170)) | Non-PBC molecular forward pass (`pbc=False`) is tensor-compatible across both repos. |
| **Conditioning (`condition_nf`)** | `condition_nf=1` wired into `EGNNDynamics`, but `ProcessedTS1x` passes all-zero `(1,1)` tensors ([transition1x.py#L144-L158](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L144-L158)) | Same (`condition_nf=1`, all-zero `(1,1)` tensors) ([transition1x.py#L143-L150](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L143-L150)) | Both repos can consume a shared conditioning vector (e.g., `[total_charge, ts_class_id]` or one-hot `ts_class` + `total_charge`) with zero architectural redesign beyond setting `condition_nf`. |

### 3.2 `conformer-search` Cross-Reference (BH Definitions, Pairing & Vetting Conventions)

Inspecting `BloomDlwlrma/conformer-search` (`main`, `origin/feat/notebooks-bh-validation`, and `origin/research/cheminfor-seeding-bases-topology`) established the upstream Buchwald–Hartwig domain conventions that our `(R, TS, P)` schema should stay aligned with:

1. **Host-first + external-partner-appended atom ordering** (`src/conformer_search/reaction/spec.py`, `partners.py`):
   - Combined-system atom indices always place the explicit-H host reactant first (`Chem.AddHs` order), followed by each external partner (`tBuO-`, `MTBD`, etc.) in declaration order (`partner_atom_ranges`).
   - This **exact convention** is already used in `$BH_PILOT_DIR` for `DEP-TS-MTBD` and `DEP-TS-tBuO` (Section 4.4).
2. **Reaction-class active-bond definitions** (`src/conformer_search/reaction/adapters.py`):
   - `OA` (`oxidative_addition`): breaking `(aryl_c_idx, x_idx)`, forming `(pd_idx, aryl_c_idx)` and `(pd_idx, x_idx)`.
   - `amido` (`reductive_elimination`): forming `(aryl_c_idx, n_idx)`, breaking `(pd_idx, aryl_c_idx)` and `(pd_idx, n_idx)`.
   - `amine_adduct` + external base (`deprotonation`): breaking `(n_idx, n_h_idx[0])`, forming `(n_h_idx[0], base_acceptor_idx)`.
   - Note: `BHE-TS` (`amido` $\beta$-hydride elimination) adds `c_alpha_idx` and `h_beta_idx` in `$BH_PILOT_DIR` (`breaking (c_alpha_idx, h_beta_idx)`, `forming (pd_idx, h_beta_idx)`).
3. **Graph-connectivity recipe pairing** (`scripts/generate_bh_stratified_fixture.py`):
   - Removes `Pd` and compares heavy-atom canonical SMILES of remaining connected components (`ligand`, `aryl`, `halide`, `amine`/`amido`) to pair `(L, LPd, OA, amine_adduct, amido)` within a `ligand_id` across `pilot_graphs.parquet` (2,443 rows, SHA-256 `4b9d2ee99e46a9a5ec5e7276c62dbaeb4dceec47a42ed3a4441a61d6be19cfe2`).
   - Crucially, `pilot_graphs.parquet` only stores the **5 catalyst-cycle minima** (`146 L`, `146 LPd`, `717 OA`, `717 amine_adduct`, `717 amido`), NOT free substrates/products or paired TS endpoints.
4. **No-IRC TS vetting & export gates** (`src/conformer_search/reaction/vetting.py`, `src/conformer_search/dag/export.py`):
   - Vetting uses Short et al. (2023): single imaginary frequency `< -40 cm^-1`, active-bond covalent ratios in `(1.0, 1.7]`, normalized `active_bond_stretch_vector` projection `|v_stretch · v_ts| >= S0` (`0.20` for OA/RE, `0.33` for deprotonation/bond-stretch), and spectator-bond intactness.
   - Export contract enforces Parquet + XYZ/SDF + SHA-256 `export_manifest.json`, zero rejected records, and strict zero-overlap `ligand_group` splits (`train` / `val` / `test`).

---

## 4. Real-Data `bh-pilot` Audit (`$BH_PILOT_DIR`)

All statistics below were measured directly on the single-GPU Linux training host from `$BH_PILOT_DIR` (`units_records.jsonl`, `units_records.parquet`, `excluded_records.jsonl`, `dataset_summary.json`, `sdfs/`, `xyzs/`, `pyg_raw/`, `verify/units_verify_report.json`) and sibling work directories (`$BH_WORK_DIR`).

### 4.1 Directory Footprint & Git/LFS Implications

| Artifact in `$BH_PILOT_DIR` | Entries | Size (MiB) | Notes |
| :--- | ---: | ---: | :--- |
| `units_records.parquet` | 1 file (4,117 rows, 31 cols) | 11.23 | Compact columnar metadata + `coords_uma` |
| `units_records.jsonl` | 1 file (4,117 lines) | 31.54 | Full metadata including `smiles_to_input_order` & `reactive_atom_detail` |
| `units_records.csv` | 1 file | 3.19 | Tabular metadata without coordinates |
| `units_bench_manifest.json` | 1 file | 9.15 | Benchmark manifest |
| `excluded_records.jsonl` | 1 file (1,044 lines) | 0.14 | Excluded minima/TS records + rejection reasons |
| `sdfs/` | 4,117 V2000 `.sdf` files | 36.69 | Zero-arrow disconnected fragments; 0 Pd bonds |
| `xyzs/` | 4,117 `.xyz` files | 19.88 | Exact `symbols` (`units_smiles`) atom order |
| `pyg_raw/` | 4 `.npy` files (`all`, `train`, `val`, `test`) | **217.47** | **`bh_all_0.npy` is 108.74 MiB (>100 MiB GitHub limit)**; `train` 81.36 MiB, `val` 15.22 MiB, `test` 12.15 MiB |

### 4.2 Exact Species Counts, Ligand-Grouped Splits, Atom Counts, Charges & Provenance

- **Total clean records**: **4,117** (`train = 3,092`, `val = 553`, `test = 472`); **excluded**: **1,044**.
- **Unique ligands**: **146** total (`train = 116`, `val = 19`, `test = 11`); **cross-split ligand overlap = 0** (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`).
- **Distinct elements (12)**: `H` (233,400), `C` (186,030), `N` (13,846), `O` (7,740), `P` (4,437), `Pd` (3,975), `F` (3,214), `Br` (1,485), `Cl` (1,195), `S` (572), `I` (169), `Si` (95). Total atoms across dataset: **456,158**.
- **Multiplicity**: `1` (closed-shell singlet) for **4,117 / 4,117 (100%)** records.
- **Geometry provenance**: **0 / 4,117** UMA-converged (`uma_converged = False`, `uma_opt_skipped = True`, `sp_pending = True`, `uma_energy_ha = null`, `orca_energy_ha = null`). All 1,924 minima have `opt_conv_tier = "sampling_only_xtb_md"` (`ts_status = "minimum_xtb_sampled"`); all 2,193 TS records have `opt_conv_tier = "sampling_only_xtb_steered_md"` (`ts_status = "steered_seed"`).

| Species (`ts_class`) | Role | Clean Total | Train | Val | Test | Excl. | Uniq. `graph_id` | Uniq. `ligand_id` | `n_atoms` (min / med / p90 / max) | Total Charge Dist. | Exported `n_fragments` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- | :--- |
| `L` | Min | 142 | 114 | 17 | 11 | 3 | 142 | 142 | 22 / 65 / 91 / 113 | `{0: 142}` | `{1: 142}` |
| `LPd` | Min | 99 | 77 | 14 | 8 | 29 | 99 | 99 | 23 / 66 / 92 / 114 | `{0: 99}` | `{2: 99}` |
| `OA` | Min | 591 | 445 | 75 | 71 | 99 | 591 | 134 | 38 / 91 / 124 / 171 | `{0: 591}` | `{4: 591}` |
| `amine_adduct` | Min | 526 | 391 | 70 | 65 | 71 | 526 | 135 | 56 / 117 / 151 / 194 | `{0: 459, +1: 67}` | `{4: 67, 5: 459}` |
| `amido` | Min | 566 | 423 | 76 | 67 | 115 | 566 | 134 | 54 / 115 / 150 / 196 | `{0: 566}` | `{4: 566}` |
| **`OA-TS`** | TS | **575** | 432 | 75 | 68 | 114 | 575 | 130 | 38 / 91 / 124 / 171 | `{0: 575}` | `{4: 575}` |
| **`RE-TS`** | TS | **542** | 407 | 74 | 61 | 138 | 542 | 132 | 54 / 115 / 150 / 196 | `{0: 542}` | `{4: 542}` |
| **`DEP-TS-MTBD`** | TS | **370** | 282 | 52 | 36 | 210 | 370 | 117 | 82 / 140 / 176 / 224 | `{0: 309, +1: 61}` | `{5: 61, 6: 309}` |
| **`DEP-TS-tBuO`** | TS | **429** | 320 | 59 | 50 | 159 | 429 | 123 | 70 / 127 / 164 / 208 | `{-1: 372, 0: 57}` | `{5: 57, 6: 372}` |
| **`BHE-TS`** | TS | **277** | 201 | 41 | 35 | 106 | 277 | 98 | 58 / 117 / 156 / 196 | `{0: 277}` | `{4: 277}` |
| **Total** | — | **4,117** | **3,092** | **553** | **472** | **1,044** | — | **146** | **22 / — / — / 224** | `{-1: 372, 0: 3,617, +1: 128}` | `1..6` |

**Why `amine_adduct` / `DEP-TS-*` have two charge states**:
- **100%** of the `67` cationic `amine_adduct` (`+1`, `n_fragments=4`, `x_idx < 0`), `61` cationic `DEP-TS-MTBD` (`+1`, `n_fragments=5`), and `57` neutral `DEP-TS-tBuO` (`0`, `n_fragments=5`) belong to **`bis_P` (bidentate phosphine) ligands**, where the coordinated halide `X-` has already dissociated prior to amine coordination (`[L2Pd(Ar)(HNR2)]+`).
- All `mono_P`, `mono_P_hetero`, and `NHC` complexes retain `X-` on Pd (`charge = 0` for `amine_adduct` and `DEP-TS-MTBD`; `charge = -1` for `DEP-TS-tBuO`).

### 4.3 Pd `DATIVE` Bonds, Atom-Mapping, and `pyg_raw` Representation

- **SMILES vs exported 3D**:
  - Raw `smiles`: **3,975 / 4,117** contain RDKit dative arrows (`->` / `<-`) — i.e., **100%** of Pd-bearing records (`4,117 - 142 L = 3,975`).
  - Exported `units_smiles`: **0 / 4,117** contain arrows (`n_zero_arrow_violations = 0`). To bypass `molop`/OpenBabel dative-bond failures, the exporter severed all Pd-incident bonds into dot-separated charged fragments (e.g., `L.[Pd+2].[Br-].[Ar-]`), yielding `n_fragments = 2` (`LPd`), `4` (`OA`/`amido`/`BHE-TS`/`RE-TS`), `4–5` (`amine_adduct`), and `5–6` (`DEP-TS-*`).
  - Exported V2000 `.sdf` files (2,443 audited: all 2,193 TS + 250 minima): **0 Pd-incident bonds** (`DATIVE`: 0, `ZERO`: 0; only `SINGLE`: 220,510, `AROMATIC`: 66,313, `DOUBLE`: 1,976, `TRIPLE`: 126).
- **Atom mapping & ordering**:
  - **0 / 4,117** `smiles`, `units_smiles`, or audited `.sdf` files carry RDKit atom-map numbers (`:N` or `AtomMapNum != 0`).
  - **100%** of audited `.sdf` and `.xyz` files are in `symbols` (`units_smiles`) order, NOT `symbols_input_order` (`pilot_graphs.parquet` order).
  - Crucially, `units_records.jsonl` stores the exact bijective permutation `smiles_to_input_order` (`perm[smiles_idx] = input_idx`) for every record, plus `reactive_atom_detail.roles` and `active_bond_pairs` in **input order**!
- **Current `pyg_raw/bh_*.npy` structure**:
  - `dtype=object` array of shape `(N_records, 6)`: `[symbols_list, coords_float32_Nx3, pyg_feature_tensors_list_len6, rdkit_Mol_object, frag_atom_index_tuples, reactive_atom_indexes]`. This is a UniTS `MultiDatasetV2` single-geometry format — incompatible with `React-OT`/`OAReactDiff` `(R, TS, P)` loaders and unsuitable for cross-repo sharing (embeds pickled RDKit `Mol` objects and exceeds 100 MiB).

### 4.4 Per-TS-Class Stoichiometry & Double-Ended `(R, TS, P)` Pairing Feasibility

In `$BH_PILOT_DIR`, `paired_graph_id` is populated **only** on `amine_adduct` (526/526) and `amido` (566/566) to link them reciprocally (`457` mutual clean pairs; remainder excluded or failed). All `2,193` TS rows have `paired_graph_id = null`, but share their anchor minimum's exact `graph_id` (`2,091 / 2,193` have that anchor in clean minima; the remaining `102` anchors are in `excluded_records.jsonl`).

| TS Class | Elementary Step | Clean TS (Tr / Va / Te) | Available Anchor Min (Clean / Excl.) | Host Atom-Order Match & Kabsch RMSD (Med / Max) | Active-Bond Shift (Min → TS Med) | Stoichiometry Delta vs Available Minima | Opposite Endpoint in 3D? | Direct `(R, TS, P)` Feasible Today? |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: | :---: |
| **`OA-TS`** | `LPd + ArX → OA` | **575** (432 / 75 / 68) | **P = `OA`**: 559 / 16 | **559/559** (100% both orders); 0.268 / 0.393 Å | `C_aryl-X`: 3.072→2.147 Å (−0.925); `Pd-C`: 1.985→2.033 Å (+0.048); `Pd-X`: 2.391→2.169 Å (−0.222) | `OA-TS − OA = ∅` (Δq=0, 559/559). `OA-TS − LPd = ArX` (435/575 have clean same-ligand `LPd`) | **No `R`**: 0 `ArX` 3D geoms; 140 lack clean `LPd` | **NO** (has `TS`, `P`; missing `R = LPd + ArX`) |
| **`RE-TS`** | `amido → LPd + ArNR2` | **542** (407 / 74 / 61) | **R = `amido`**: 532 / 10 | **532/532** (100% both orders); 0.249 / 0.363 Å | `C_aryl-N`: 2.831→1.956 Å (−0.875); `Pd-C`: 1.994→1.977 Å (−0.017); `Pd-N`: 2.049→1.954 Å (−0.095) | `RE-TS − amido = ∅` (Δq=0, 532/532). `RE-TS − LPd = ArNR2` (414/542 have clean `LPd`) | **No `P`**: 0 `ArNR2` 3D geoms; 128 lack clean `LPd` | **NO** (has `R`, `TS`; missing `P = LPd + ArNR2`) |
| **`BHE-TS`** | `amido → LPd(H)(Ar) + imine` | **277** (201 / 41 / 35) | **R = `amido`**: 267 / 10 | **267/267** (100% both orders); 0.287 / 0.465 Å | `C_α-H_β`: 1.103→1.420 Å (+0.317); `Pd-H_β`: 3.231→1.932 Å (−1.299) | `BHE-TS − amido = ∅` (Δq=0, 267/267) | **No `P`**: 0 `LPd(H)(Ar)` / `imine` 3D geoms | **NO** (has `R`, `TS`; missing `P = LPd(H)(Ar) + imine`) |
| **`DEP-TS-MTBD`** | `amine_adduct + MTBD → amido + [MTBD-H]+ (+ X-)` | **370** (282 / 52 / 36) | **R_host = `amine_adduct`**: 344 / 26; **P_host = `amido`**: 303/344 | **344/344** host prefix match (100%) + fixed 26-atom `MTBD` tail; 0.322 / 0.740 Å | `N-H`: 1.023→1.309 Å (+0.286) | `TS − amine_adduct = C8H15N3` (Δq=0, 344/344). `TS − amido = C8H16N3+` (Δq=+1, 53 `bis_P`) or `C8H16N3X` (Δq=0, 250 halide: 148 Br, 87 Cl, 15 I) | **Partial**: isolated `MTBD_opt.xyz` exists in sibling dir; **0** docked `R`, **0** `[MTBD-H]+` / `X-` for `P` | **NO** (needs docked `R` & full `P = amido + [MTBD-H]+ [+ X-]`) |
| **`DEP-TS-tBuO`** | `amine_adduct + tBuO- → amido + tBuOH (+ X-)` | **429** (320 / 59 / 50) | **R_host = `amine_adduct`**: 389 / 40; **P_host = `amido`**: 340/389 | **389/389** host prefix match (100%) + fixed 14-atom `tBuO-` tail; 0.273 / 0.625 Å | `N-H`: 1.022→1.262 Å (+0.240) | `TS − amine_adduct = C4H9O-` (Δq=−1, 389/389). `TS − amido = C4H10O` (Δq=0, 50 `bis_P`) or `C4H10OX-` (Δq=−1, 290 halide: 180 Br, 95 Cl, 15 I) | **Partial**: isolated `tBuO_opt.xyz` exists in sibling dir; **0** docked `R`, **0** `tBuOH` / `X-` for `P` | **NO** (needs docked `R` & full `P = amido + tBuOH [+ X-]`) |

**Sibling artifact check (`$BH_WORK_DIR`)**:
- A sibling UMA minima baseline (`pilot_uma_optimized_structures.parquet`, 2,443 rows) contains **2,442** UMA-converged minima (`2,052` topology-passing: `146 L`, `139 LPd`, `683 OA`, `671 amido`, `413 amine_adduct`), which can replace xTB-MD anchor minima in Phase 1/2 — **but still contains zero free substrates/products or TS structures**.
- Sibling TS calibration runs (`run_v1`–`run_v3`) probed only 9 systems (`BHE-TS`, `DEP-TS-tBuO`, `DEP-TS-MTBD`) with `1/6` logged converged saddle (`DEP-TS-MTBD`) and `0` IRC-verified pairs.

---

## 5. Proposed Canonical Shared `(R, TS, P)` Dataset Schema (`bh_rtp.v1`)

To serve **both** `React-OT` (`SBModule`/`EnSB`) and `OAReactDiff` (`DDPMModule`/`EnVariationalDiffusion`) from a single source of truth without duplicating data or violating either model's invariants, we propose **`bh_rtp.v1`**.

### 5.1 On-Disk Directory Layout & Git/LFS Policy

```text
data/bh_rtp_v1/
├── manifest.json                 # Schema version, element vocab, split stats, SHA-256 of every file (git)
├── reactions.parquet             # 1 row per (R, TS, P) triple; metadata only, no coordinates (~1-3 MiB, git)
├── splits/
│   ├── train_coords.npz          # Sharded/compressed float32 ragged coordinate arrays (<50 MiB, Git LFS or artifact store)
│   ├── val_coords.npz            # (<15 MiB, Git LFS or artifact store)
│   └── test_coords.npz           # (<15 MiB, Git LFS or artifact store)
└── audit/
    ├── rejected_triples.jsonl    # Immutable rejection ledger (atom-balance, clash, alignment, or vetting failures)
    └── split_overlap_report.json # Machine-verified 0 ligand overlap across train/val/test
```

- **Why Parquet + compressed split `.npz` instead of pickled `.pkl` or `pyg_raw/*.npy`**:
  - Zero pickle security/version fragility (`RDKit`/`PyG` version lock-in eliminated).
  - Keeps every individual file well below GitHub's 100 MiB ceiling (estimate for 2,193 triples × avg 116 atoms × 3 states × 3 `float32`: ~9.1 MiB uncompressed total, ~5 MiB compressed — easily `<15 MiB` per split!).
  - Still track `splits/*_coords.npz` via Git LFS (or external dataset registry referenced by `manifest.json` SHA-256) so git history stays clean as dataset size scales beyond the pilot.

### 5.2 Exact Schema Contract (`reactions.parquet` + `*_coords.npz`)

#### A. Metadata Table (`reactions.parquet`)

| Column | Arrow Type | Nullable | Contract / Semantics |
| :--- | :--- | :---: | :--- |
| `reaction_id` | `string` | No | Globally unique deterministic ID, e.g. `bh_g00839_OA-TS_c00` |
| `source_graph_id` | `int64` | No | Upstream `pilot_graphs.parquet` `graph_id` of the anchor template |
| `paired_anchor_graph_id` | `int64` | Yes | Reciprocal minimum `graph_id` (e.g., `amido` for `DEP-TS-*`), else null |
| `ligand_id` | `int64` | No | Ligand group identifier (split key; 0 cross-split overlap enforced) |
| `ligand_class` | `string` | No | One of `mono_P`, `bis_P`, `NHC`, `mono_P_hetero` |
| `split` | `string` | No | One of `train`, `val`, `test` (inherited verbatim from `bh-pilot` 116/19/11 split) |
| `ts_class` | `string` | No | One of `OA-TS`, `RE-TS`, `DEP-TS-MTBD`, `DEP-TS-tBuO`, `BHE-TS` |
| `ts_class_id` | `int8` | No | Fixed enum `{OA-TS:0, RE-TS:1, DEP-TS-MTBD:2, DEP-TS-tBuO:3, BHE-TS:4}` |
| `n_atoms` | `int32` | No | Identical atom count $N$ across `R`, `TS`, and `P` |
| `total_charge` | `int8` | No | Exact conserved net charge across `(R, TS, P)` (`-1`, `0`, or `+1`) |
| `multiplicity` | `int8` | No | Spin multiplicity (`1` for all current BH pilot records) |
| `is_single_fragment_r` / `_p` | `bool` | No | Whether `R` or `P` is a single covalent+dative complex (maps to `single_fragment` for legacy compatibility) |
| `endpoint_tier` | `string` | No | Enum: `single_ended_xtb_seed` (Phase 0 smoke only), `uma_relaxed_from_xtb_ts` (Phase 1), `uma_vetted_double_ended` (Phase 2) |
| `is_double_ended_complete` | `bool` | No | `True` **only** when `R`, `TS`, and `P` all have physically valid 3D coordinates with verified endpoint topologies |
| `r_provenance`, `ts_provenance`, `p_provenance` | `string` | No | Level of theory + origin (e.g. `uma_s1p1_anysolv_thf_pushoff`, `xtb_steered_md_seed`, `uma_s1p1_anysolv_thf_rsprfo`) |
| `ts_imag_freq_cm1` | `float32` | Yes | Imaginary frequency of TS (null until Phase 2 Hessian) |
| `r_energy_ha`, `ts_energy_ha`, `p_energy_ha` | `float64` | Yes | Single-PES `UMA-S-1.1 + AnySolv(THF)` energies (Hartree) |
| `active_bond_pairs_json` | `string` | No | JSON list of `{"i": int, "j": int, "kind": "forming"|"breaking"}` in canonical `input_order` |
| `dative_edges_json` | `string` | No | JSON list of `[donor_idx, pd_idx]` pairs in canonical `input_order` (preserves Pd coordination without RDKit arrow crashes) |
| `covalent_edges_r_json`, `covalent_edges_p_json` | `string` | No | Non-dative covalent bond lists for `R` and `P` in canonical `input_order` |
| `r_p_kabsch_rmsd`, `ts_r_kabsch_rmsd`, `ts_p_kabsch_rmsd` | `float32` | Yes | Heavy+all-atom Kabsch RMSD (Å) in `same_order=True` verifying alignment |
| `coord_split_idx` | `int64` | No | Row index into `splits/{split}_coords.npz` |
| `source_sha256` | `string` | No | SHA-256 provenance digest of upstream geometry records |

#### B. Sharded Coordinate & Atom-Feature Store (`splits/{split}_coords.npz`)

Stored as flat concatenated CSR-indexed arrays (zero object arrays, zero pickle, fast memory-mapped slicing):

| Array Key | Shape | Dtype | Contract |
| :--- | :--- | :--- | :--- |
| `ptr` | `(M + 1,)` | `int64` | CSR offsets (`ptr[k]:ptr[k+1]` spans the $N_k$ atoms of reaction `k`) |
| `atomic_numbers` | `(ΣN,)` | `int16` | Shared atomic numbers $Z$ for `R`, `TS`, and `P` (strictly identical across all 3 states!) |
| `r_pos`, `ts_pos`, `p_pos` | `(ΣN, 3)` | `float32` | Coordinates in Å, **zero-COM per state**, rigidly Kabsch-aligned `P → R` and `TS → R` (`same_order=True`) |
| `ts_guess_pos` | `(ΣN, 3)` | `float32` | Optional precomputed IDPP/linear TS guess (`NaN` if omitted) |
| `atom_formal_charge_r`, `_p` | `(ΣN,)` | `int8` | Per-atom formal charges in `R` and `P` (optional auxiliary feature) |
| `component_mask` | `(ΣN,)` | `int8` | Chemical role mask: `0=ligand`, `1=Pd`, `2=aryl`, `3=halide`, `4=amine/amido`, `5=external_base` |
| `reactive_mask` | `(ΣN,)` | `uint8` | `1` for reaction-core atoms (`pd`, `donor`, `aryl_c`, `x`, `n`, `n_h`, `c_alpha`, `h_beta`, `base_acceptor`), `0` for spectator atoms |

### 5.3 Shared Element Vocabulary, Fragment Masks, and Pd `DATIVE` Handling

1. **Canonical 12-element `BH_ATOM_MAPPING`** (strictly ordered by atomic number $Z$, superset of Transition1x `{1, 6, 7, 8, 9}` if desired or compact 12-class index):
   ```python
   # Preserves Transition1x indices 0..4 for optional weight transfer from pretrained-ts1x checkpoints!
   BH_ATOM_MAPPING = {
       1: 0,   # H
       6: 1,   # C
       7: 2,   # N
       8: 3,   # O
       9: 4,   # F
       14: 5,  # Si
       15: 6,  # P
       16: 7,  # S
       17: 8,  # Cl
       35: 9,  # Br
       46: 10, # Pd
       53: 11, # I
   }
   ```
   - **Why keep indices `0..4` identical to `H, C, N, O, F`**: Enables warm-starting `EGNNDynamics` / `LEFTNet` encoder weights from existing `reactot-pretrained.ckpt` / `pretrained-ts1x-diff.ckpt` checkpoints by copying the first 5 one-hot input columns + atomic-number column and zero/Xavier-initializing columns `5..11` (corresponding to `node_nfs = [16, 16, 16]`, i.e., `3 pos + 12 one_hot + 1 atomic_num`).
2. **Fragment & role masking**:
   - **Model-level fragments (`n_fragment = 3`)**: `idx=0` (`R`), `idx=1` (`TS`), `idx=2` (`P`), preserving `fragment_names = ["R", "TS", "P"]`, `n_frag_switch ∈ {0, 1, 2}`, and `subgraph_mask` identically in both `React-OT` and `OAReactDiff`.
   - **Optional chemical-role & reaction-core masks**: `component_mask` (`0..5`) and `reactive_mask` (`0/1`) are stored per atom in `*_coords.npz` so downstream loss weighting (e.g., upweighting reaction-core atoms in `EnSB` MSE) or auxiliary node features (`node_nfs + 1` or `+ 6`) can be toggled cleanly without changing the on-disk schema.
   - **Conditioning tensor (`condition`)**: Shape `(B, 6)` float/int encoding `[total_charge, one_hot(ts_class_id, 5)]` (`condition_nf = 6`), replacing the dummy all-zero `(B, 1)` tensor in both repos so the model distinguishes `RE-TS` vs `BHE-TS` (which share identical `amido` reactant graphs!) and neutral vs charged `DEP-TS-*` complexes!
3. **Pd `DATIVE` bond representation**:
   - Never rely on RDKit SMILES `->`/`<-` or SDF bond blocks at training time. Both `React-OT` (`EnSB` + `LEFTNet`) and `OAReactDiff` (`EnVariationalDiffusion` + `LEFTNet`) operate purely on `(pos, one_hot(Z), Z)` with `edge_nf = 0`.
   - Store `dative_edges_json` explicitly in `reactions.parquet` so (a) topology/intactness vetting checks Pd–donor coordination cleanly without OpenBabel/molop, and (b) future `edge_nf > 0` graph-conditioned runs can embed `{NONE, SINGLE, DOUBLE, TRIPLE, AROMATIC, DATIVE}` deterministically.

### 5.4 Atom-Mapping, SE(3) Alignment, and Memory Invariants for Dual-Repo Compatibility

1. **Canonical atom order (`input_order`)**:
   - Convert every `$BH_PILOT_DIR` coordinate array from `units_smiles` order back to `pilot_graphs.parquet` `input_order` using `smiles_to_input_order` (host atoms `0..N_host-1`, external partner atoms `N_host..N-1`).
   - Assert `r_atomic_numbers == ts_atomic_numbers == p_atomic_numbers` for every triple before export.
2. **SE(3) registration**:
   - Center `r_pos`, `ts_pos`, and `p_pos` individually to zero mean (`pos -= pos.mean(0)`).
   - Rigidly Kabsch-align `p_pos` onto `r_pos` and `ts_pos` onto `r_pos` using `same_order=True` (proper rotation $\det(R)=+1$, never reflecting chiral ligands!).
   - Verify no mirror inversion occurred (preserve ligand stereochemistry) and log `r_p_kabsch_rmsd`, `ts_r_kabsch_rmsd`, `ts_p_kabsch_rmsd`.
3. **Thin adapter compatibility (`ProcessedBHRTP`)**:
   - Exposes the exact `BaseDataset.__getitem__` keys (`size_{0,1,2}`, `pos_{0,1,2}`, `one_hot_{0,1,2}`, `charge_{0,1,2}`, `mask_{0,1,2}`, `condition`, optional `ts_guess`) and `BaseDataset.collate_fn` signature for both `React-OT` and `OAReactDiff`.
   - **Mandatory code fixes required in the two repos before training on `bh_rtp.v1`**:
     - `React-OT`: pass `atom_mapping=BH_ATOM_MAPPING`, `node_nfs=[16]*3`, `condition_nf=6`; extend `sampling_tools.py` `C2A` and `run_model.py` element/size guards; increase `DynamicBatchSampler` `max_num` (or switch to `mode="node"` / cutoff-pruned intra-fragment edges so $N=224$ fits comfortably in 24–48 GB VRAM) and audit `LEFTNet.cutoff` (`10.0 Å` vs `12–15 Å` or fragment-ID-based COM centering in `LEFTNet` instead of `assemble_nodemask`).
     - `OAReactDiff`: parameterize `BaseDataset` with `atom_mapping` (removing global `n_element=5`), patch `en_diffusion.py` line 365 (`: 3 + 5 + 1` → `: self.node_nfs[ii]`), port `DynamicBatchSampler` and `same_order=True` RMSD evaluation from `React-OT`.

### 5.5 Phased Construction & Fallback Plan

| Phase | Scope & Available Triples | How Endpoints Are Obtained | Allowed Usage |
| :--- | :--- | :--- | :--- |
| **Phase 0: Immediate Schema & Pipeline Smoke** | Up to **1,358** exact-stoichiometry anchor↔TS pairs (`559 OA-TS`, `532 RE-TS`, `267 BHE-TS`) + **733** `DEP-TS-*` host-matched pairs (`endpoint_tier = "single_ended_xtb_seed"`, `is_double_ended_complete = False`) | Direct reuse of `$BH_PILOT_DIR` anchor minimum + TS seed (`smiles_to_input_order` verified). No new MLIP compute. | **Smoke testing only** (dataloader, 12-element vocab, `condition_nf=6`, VRAM profiling at $N \le 224$, single-ended `R→TS` / `P→TS` sanity). **NOT valid for double-ended `R+P→TS` benchmarking.** |
| **Phase 1: Complete Double-Ended `(R, TS, P)` Pilot (Recommended Next Step)** | Target **~2,000+** full `(R, TS, P)` triples across all 5 TS classes (`endpoint_tier = "uma_relaxed_from_xtb_ts"`, `is_double_ended_complete = True`) | **TS-centric bidirectional relaxation**: from each `$BH_PILOT_DIR` TS seed, displace `±δ` along `active_bond_stretch_vector` (`conformer-search/reaction/vetting.py`) and run restrained/unrestrained `UMA-S-1.1 + AnySolv(THF)` minimization to obtain both `R` and `P` in the **exact same atom order and encounter-complex stoichiometry** (`LPd···ArX`, `LPd···ArNR2`, `LPd(H)(Ar)···imine`, `amine_adduct···Base`, `amido···[BaseH]X`). Verify endpoint bond graphs match expected `R`/`P` topologies; fall back to `partners.py` docking + UMA relaxation for any non-productive push-off. | **First true double-ended `R+P→TS` training & cross-model comparison** between `React-OT` (`EnSB`) and `OAReactDiff` (`DDPM`). |
| **Phase 2: Saddle-Vetted Production Dataset** | Vetted first-order saddles + matched UMA endpoints (`endpoint_tier = "uma_vetted_double_ended"`) | Replace xTB-steered TS geometries with `UMA-S-1.1 + AnySolv(THF)` `RS-P-RFO` saddles passing Short et al.'s 3-criterion no-IRC gate (`vetting.py`), paired with bidirectional UMA endpoints. | **Publication-grade benchmark & checkpoint training** under identical `bh_rtp.v1` schema and frozen 116/19/11 ligand splits. |

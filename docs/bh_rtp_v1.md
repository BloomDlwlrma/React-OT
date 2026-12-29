# `bh_rtp.v1` — shared paired `(R, TS, P)` Buchwald–Hartwig dataset

`bh_rtp.v1` is the single `(R, TS, P)` dataset shared by `React-OT` and the
sibling `OAReactDiff` model. It pairs every `bh-pilot` steered-xTB TS seed
with both reaction endpoints generated on the **exact same GFN2-xTB
ALPB(THF) surface** as the TS seed (`--gfn 2 --chrg <q> --uhf 0 --alpb thf`,
closed-shell singlet). No other potential energy surface (UMA / AnySolv) is
mixed in. Endpoints come from bidirectional xTB push-off relaxation along the
active-bond stretch vector; if a push-off lands on the wrong topology, a
deterministic restrained relaxation on the same PES is used (with a
topology-verified weakly restrained final geometry if the free relaxation
reverts).

## Building

The builder is repo-relative and resumable:

```bash
BH_PILOT_DIR=/path/to/bh-pilot-clean \
BH_RTP_OUT_DIR=/path/to/bh_rtp_v1 \
python scripts/build_bh_rtp.py \
  --input-dir "$BH_PILOT_DIR" --output-dir "$BH_RTP_OUT_DIR" \
  --xtb-bin /path/to/xtb --workers 16 --resume
```

`--limit-per-class N` runs a stratified pilot, `--classes OA-TS ...` restricts
to TS classes, `--only-incomplete` retries incomplete checkpoints, and
`--assemble-only` re-emits the parquet/npz/manifest from existing checkpoints.
All builder defaults live in `DEFAULTS` in `scripts/build_bh_rtp.py`; the
shared vocabulary, TS class ids, condition layout and `ProcessedBHRTP` loader
live in `reactot/dataset/bh_rtp.py`.

## Output layout and storage policy

```text
data/bh_rtp_v1/                  # committed (repo-relative, no private paths)
├── manifest.json                # SHA-256 of every artifact, counts, PES metadata, splits
└── reactions.parquet            # one row per complete (R, TS, P) triple, metadata only
data/bh_rtp_v1/splits/           # NOT committed: hosted on ModelScope
├── train_coords.npz
├── val_coords.npz
└── test_coords.npz
```

- The split `.npz` files are large binaries and stay **out of git** (see
  `.gitignore`, `data/bh_rtp_v1/splits/*.npz`); they live on ModelScope and in
  the shared build output directory used by sibling repos.
- `manifest.json` records the SHA-256 checksum and byte size of
  `reactions.parquet` and every split `.npz`, the exact xTB PES metadata
  (`xtb_pes`), per-TS-class recovery counts (`counts.by_class`), split counts
  and the zero-overlap ligand report, and any `weakly_restrained_final_cases`.
- `reactions.parquet` stores column names matching the schema contract:
  `reaction_id`, `source_graph_id`, `ligand_id`, `ligand_class`, `split`,
  `ts_class`, `ts_class_id`, `n_atoms`, `total_charge`, `multiplicity`,
  `is_double_ended_complete`, `endpoint_tier`, `r_energy_ha`, `ts_energy_ha`,
  `p_energy_ha`, `active_bond_pairs_json`, `dative_edges_json`,
  `covalent_edges_r_json`, `covalent_edges_p_json`, `r_p_kabsch_rmsd`,
  `ts_r_kabsch_rmsd`, `ts_p_kabsch_rmsd`, `coord_split_idx`, `source_sha256`,
  `endpoint_source_r`, `endpoint_source_p`.
- Each split `.npz` holds ragged CSR arrays keyed `ptr`, `atomic_numbers`,
  `r_pos`, `ts_pos`, `p_pos`, `component_mask`, `reactive_mask`,
  `atom_formal_charge_r`, `atom_formal_charge_p` (float32 coordinates,
  zero-COM per fragment, rigid Kabsch-registered with `same_order=True`).

## Reading

```python
from reactot.dataset.bh_rtp import ProcessedBHRTP, BH_ATOM_MAPPING, BH_NODE_NFS

ds = ProcessedBHRTP(data_dir="/path/to/bh_rtp_v1", split="train")
sample = ds[0]
# sample["condition"] has shape (1, 6) = [total_charge, one_hot(ts_class_id, 5)]
# BH_ATOM_MAPPING has 12 elements (H, C, N, O, F at 0..4; Si, P, S, Cl, Br, Pd, I at 5..11)
# node_nfs = 3 (pos) + 12 (one_hot) + 1 (atomic number) = 16
```

The binary split files are resolved from `data_dir`, or the `BH_RTP_DIR`
environment variable when `data_dir` is omitted.

"""Shared ``bh_rtp.v1`` paired (R, TS, P) dataset definitions and loader.

``bh_rtp.v1`` is a three-fragment (``R``, ``TS``, ``P``) reaction dataset
shared by ``React-OT`` (``EnSB`` / ``SBModule``) and sibling ``OAReactDiff``.
This module is the single source of truth for:

* ``BH_ATOM_MAPPING``: the canonical 12-element vocabulary
  ``H, C, N, O, F, Si, P, S, Cl, Br, Pd, I`` (Transition1x ``H, C, N, O, F``
  stay at indices 0-4 for weight warm-starting);
* ``TS_CLASSES`` / ``TS_CLASS_TO_ID``: the five TS classes of ``bh-pilot``;
* ``BHRTP_FEATURE_SLICES`` / ``condition_vector``: the ``condition_nf = 6``
  vector ``[total_charge, one_hot(ts_class_id, 5)]`` (``total_charge`` and
  ``ts_class_id`` are also exposed separately so ``OAReactDiff`` can slice a
  1-column or 6-column condition);
* ``ProcessedBHRTP``: a ``BaseDataset``-compatible loader returning the
  ``React-OT``-ready keys ``size_{0,1,2}``, ``pos_{0,1,2}``,
  ``one_hot_{0,1,2}``, ``charge_{0,1,2}``, ``mask_{0,1,2}`` and
  ``condition`` of shape ``(1, 6)``.

On-disk ``bh_rtp.v1`` layout (see ``scripts/build_bh_rtp.py``)::

    <root>/manifest.json
    <root>/reactions.parquet
    <root>/splits/{train,val,test}_coords.npz

The binary split files are hosted on ModelScope and are NOT committed to the
git repository; point ``ProcessedBHRTP`` at a local checkout via ``data_dir``
or the ``BH_RTP_DIR`` environment variable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

BH_SCHEMA_VERSION = "bh_rtp.v1"
ENDPOINT_TIER_XTB = "xtb_relaxed_from_xtb_ts"

# Canonical 12-element vocabulary. Indices 0-4 equal Transition1x ATOM_MAPPING
# ({1:0, 6:1, 7:2, 8:3, 9:4}) so pretrained encoder columns warm-start.
BH_ATOM_MAPPING: Dict[int, int] = {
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
BH_ELEMENT_SYMBOLS: List[str] = ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "Pd", "I"]
BH_ATOMIC_NUMBERS: List[int] = [int(z) for z in sorted(BH_ATOM_MAPPING)]
SYMBOL_TO_ATOMIC_NUMBER: Dict[str, int] = {
    1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl", 35: "Br", 46: "Pd", 53: "I",
}
SYMBOL_TO_ATOMIC_NUMBER = {v: k for k, v in SYMBOL_TO_ATOMIC_NUMBER.items()}

# Five TS classes in canonical fixed-id order.
TS_CLASSES: List[str] = ["OA-TS", "RE-TS", "DEP-TS-MTBD", "DEP-TS-tBuO", "BHE-TS"]
TS_CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(TS_CLASSES)}
TS_CLASS_TO_NAME: Dict[int, str] = {idx: name for name, idx in TS_CLASS_TO_ID.items()}
TS_CLASS_TO_TEMPLATE: Dict[str, str] = {
    "OA-TS": "OA",
    "RE-TS": "amido",
    "DEP-TS-MTBD": "amine_adduct",
    "DEP-TS-tBuO": "amine_adduct",
    "BHE-TS": "amido",
}

# Element symbols present in each TS class, derived from the full upstream
# 2,193-seed bh-pilot TS population (units_records.jsonl `symbols_input_order`).
# Every class except BHE-TS contains all 12 elements; BHE-TS has 11 (no iodine).
BH_TS_CLASS_ELEMENT_SYMBOLS: Dict[str, List[str]] = {
    "OA-TS": ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "Pd", "I"],
    "RE-TS": ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "Pd", "I"],
    "DEP-TS-MTBD": ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "Pd", "I"],
    "DEP-TS-tBuO": ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "Pd", "I"],
    "BHE-TS": ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "Pd"],
}

# Conditioning vector layout (condition_nf = 6).
CONDITION_NF = 6
TOTAL_CHARGE_MIN = -1
TOTAL_CHARGE_MAX = 1
BHRTP_FEATURE_SLICES: Dict[str, slice] = {
    "total_charge": slice(0, 1),
    "ts_class_one_hot": slice(1, 6),
}

# Node feature layout for React-OT (pos + one_hot(Z) + Z).
BH_N_ELEMENTS = len(BH_ATOM_MAPPING)
BH_NODE_NFS = 3 + BH_N_ELEMENTS + 1  # 16

# Component mask contract (int8 per atom).
COMPONENT_LABEL_TO_ID: Dict[str, int] = {
    "ligand": 0,
    "palladium": 1,
    "aryl": 2,
    "halide": 3,
    "amine_amido": 4,
    "external_base": 5,
}

# Per-class covalent bond-length ratios used by the builder (single source).
_METAL_COVALENT_RATIOS: Dict[Tuple[str, str], float] = {
    ("H", "Pd"): 1.30, ("C", "Pd"): 1.30, ("N", "Pd"): 1.30, ("P", "Pd"): 1.30,
    ("O", "Pd"): 1.20, ("F", "Pd"): 1.20, ("Cl", "Pd"): 1.20, ("Br", "Pd"): 1.20, ("I", "Pd"): 1.20,
}
_POLAR_H_RATIOS: Dict[Tuple[str, str], float] = {
    ("H", "N"): 1.20, ("H", "O"): 1.25,
}
_DATIVE_BOND_MAX_RATIO = 1.25


def covalent_bond_ratio(symbol_a: str, symbol_b: str) -> float:
    """Covalent bond-length scale (multiplies r_a + r_b) for perception/verification."""
    pair = (symbol_a, symbol_b) if symbol_a <= symbol_b else (symbol_b, symbol_a)
    if pair in _METAL_COVALENT_RATIOS:
        return _METAL_COVALENT_RATIOS[pair]
    if pair in _POLAR_H_RATIOS:
        return _POLAR_H_RATIOS[pair]
    return 1.15


def dative_bond_ratio() -> float:
    return _DATIVE_BOND_MAX_RATIO


covalent_bond_carbonyl_ratio = covalent_bond_ratio
covalent_bond_metal_ratio = covalent_bond_ratio
DATIVE_BOND_MAX_RATIO = _DATIVE_BOND_MAX_RATIO


def condition_vector(total_charge: int, ts_class_id: int) -> np.ndarray:
    """Return the ``condition_nf = 6`` float32 vector ``[total_charge, one_hot(ts_class_id, 5)]``."""
    vec = np.zeros(CONDITION_NF, dtype=np.float32)
    vec[0] = float(total_charge)
    vec[1 + int(ts_class_id)] = 1.0
    return vec


def resolve_data_dir(data_dir: Optional[str | Path] = None) -> Path:
    """Resolve the ``bh_rtp.v1`` directory from an argument or ``$BH_RTP_DIR``."""
    if data_dir is None:
        data_dir = os.environ.get("BH_RTP_DIR")
    if data_dir is None:
        data_dir = Path(__file__).resolve().parents[2] / "data" / "bh_rtp_v1"
    return Path(data_dir)


def verify_manifest(data_dir: str | Path, check_files: Sequence[str] = ("reactions.parquet",)) -> Dict[str, Any]:
    """Verify SHA-256 digests recorded in ``manifest.json`` for present files.

    Missing files listed in the manifest (for example split ``*.npz`` files that
    live on ModelScope rather than in git) are reported as ``"missing"`` rather
    than treated as errors.
    """
    import hashlib

    root = Path(data_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    report: Dict[str, str] = {}
    files = manifest.get("files", {})
    for rel in check_files:
        entry = files.get(rel)
        if entry is None:
            report[rel] = "not_in_manifest"
            continue
        path = root / rel
        if not path.is_file():
            report[rel] = "missing"
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        report[rel] = "ok" if digest.hexdigest() == entry["sha256"] else "mismatch"
    return report


class ProcessedBHRTP(Dataset):
    """Three-fragment ``(R, TS, P)`` dataset for ``bh_rtp.v1``.

    Parameters
    ----------
    data_dir:
        Directory holding ``reactions.parquet`` and ``splits/{split}_coords.npz``.
        Defaults to ``$BH_RTP_DIR`` or ``<repo>/data/bh_rtp_v1``.
    split:
        One of ``"train"``, ``"val"``, ``"test"``.
    include_non_clean:
        Default ``False``: only clean rows are returned
        (``is_clean == True``, i.e. ``is_double_ended_complete`` and both
        ``endpoint_source_r`` / ``endpoint_source_p`` in
        ``{"pushoff", "restrained_fallback"}``).  Rows whose endpoint came from
        ``restrained_weak`` or is ``failed`` are excluded from training
        consumption.  Set ``True`` for diagnostics only.  Even with
        ``include_non_clean=True``, rows that have no stored coordinates
        (``coord_split_idx < 0``, e.g. the single failed BHE-TS row) are skipped
        and never indexed.
    max_reactions:
        Optional cap on the number of reactions loaded (useful for smoke tests).
    """

    CLEAN_ENDPOINT_SOURCES = ("pushoff", "restrained_fallback")

    def __init__(
        self,
        data_dir: Optional[str | Path] = None,
        split: str = "train",
        include_non_clean: bool = False,
        center: bool = False,
        max_reactions: Optional[int] = None,
        atom_mapping: Optional[Dict[int, int]] = None,
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        self.data_dir = resolve_data_dir(data_dir)
        self.split = split
        self.center = center
        self.include_non_clean = bool(include_non_clean)
        self.atom_mapping = dict(BH_ATOM_MAPPING if atom_mapping is None else atom_mapping)
        self.n_element = len(self.atom_mapping)
        self.n_fragments = 3
        self.condition_nf = CONDITION_NF

        parquet_path = self.data_dir / "reactions.parquet"
        self.rows: List[Dict[str, Any]] = []
        self._load_parquet(parquet_path, split, self.include_non_clean, max_reactions)
        self._load_split_npz(self.data_dir / "splits" / f"{split}_coords.npz")

    # -- loading ---------------------------------------------------------
    @staticmethod
    def is_clean_row(row: Dict[str, Any]) -> bool:
        """True only for fully clean rows consumable by training."""
        if not bool(row.get("is_double_ended_complete")):
            return False
        if "is_clean" in row and row["is_clean"] is not None:
            return bool(row["is_clean"])
        return (row.get("endpoint_source_r") in ProcessedBHRTP.CLEAN_ENDPOINT_SOURCES
                and row.get("endpoint_source_p") in ProcessedBHRTP.CLEAN_ENDPOINT_SOURCES)

    def _load_parquet(self, path: Path, split: str, include_non_clean: bool, max_reactions: Optional[int]) -> None:
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        columns = table.column_names
        required = {"reaction_id", "split", "ts_class", "ts_class_id", "total_charge",
                    "is_double_ended_complete", "coord_split_idx", "endpoint_source_r", "endpoint_source_p"}
        missing = required - set(columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        for row in table.to_pylist():
            if row["split"] != split:
                continue
            # Rows without stored coordinates (coord_split_idx < 0, e.g. the single
            # failed BHE-TS record) are not indexable in the split npz and are never
            # exposed by the dataset, even with include_non_clean=True.
            if int(row["coord_split_idx"]) < 0:
                continue
            if not include_non_clean and not self.is_clean_row(row):
                continue
            self.rows.append(row)
            if max_reactions is not None and len(self.rows) >= max_reactions:
                break
        if not self.rows:
            raise ValueError(f"no reactions found for split={split} in {path}")

    def _load_split_npz(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(
                f"split coordinates not found at {path}; bh_rtp.v1 binaries are hosted on ModelScope "
                f"(set BH_RTP_DIR or pass data_dir to a local copy)"
            )
        with np.load(path, allow_pickle=False) as data:
            self.ptr = np.asarray(data["ptr"], dtype=np.int64)
            self.atomic_numbers = np.asarray(data["atomic_numbers"], dtype=np.int16)
            self.r_pos = np.asarray(data["r_pos"], dtype=np.float32)
            self.ts_pos = np.asarray(data["ts_pos"], dtype=np.float32)
            self.p_pos = np.asarray(data["p_pos"], dtype=np.float32)
            self.component_mask = np.asarray(data["component_mask"], dtype=np.int8)
            self.reactive_mask = np.asarray(data["reactive_mask"], dtype=np.uint8)
            self.atom_formal_charge_r = np.asarray(data["atom_formal_charge_r"], dtype=np.int8)
            self.atom_formal_charge_p = np.asarray(data["atom_formal_charge_p"], dtype=np.int8)

    # -- dataset protocol ------------------------------------------------
    def __len__(self) -> int:
        return len(self.rows)

    def _slice(self, row: Dict[str, Any]):
        idx = int(row["coord_split_idx"])
        if idx < 0:
            raise ValueError(
                f"reaction {row.get('reaction_id')!r} has no stored coordinates (coord_split_idx={idx}); "
                "incomplete rows cannot be indexed"
            )
        if idx + 1 >= len(self.ptr):
            raise IndexError(f"coord_split_idx {idx} out of range for split array of {len(self.ptr) - 1} reactions")
        start, end = int(self.ptr[idx]), int(self.ptr[idx + 1])
        return start, end

    def get_reaction(self, index: int) -> Dict[str, Any]:
        """Return raw numpy metadata + coordinates for one reaction."""
        row = self.rows[index]
        start, end = self._slice(row)
        return {
            "row": row,
            "start": start,
            "end": end,
            "atomic_numbers": self.atomic_numbers[start:end].copy(),
            "r_pos": self.r_pos[start:end].copy(),
            "ts_pos": self.ts_pos[start:end].copy(),
            "p_pos": self.p_pos[start:end].copy(),
            "component_mask": self.component_mask[start:end].copy(),
            "reactive_mask": self.reactive_mask[start:end].copy(),
            "atom_formal_charge_r": self.atom_formal_charge_r[start:end].copy(),
            "atom_formal_charge_p": self.atom_formal_charge_p[start:end].copy(),
        }

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.get_reaction(index)
        row = item["row"]
        z = item["atomic_numbers"]
        if any(int(num) not in self.atom_mapping for num in z):
            missing = sorted({int(num) for num in z if int(num) not in self.atom_mapping})
            raise ValueError(f"atomic numbers {missing} are outside BH_ATOM_MAPPING")
        element_idx = np.array([self.atom_mapping[int(num)] for num in z], dtype=np.int64)
        one_hot = np.zeros((len(z), self.n_element), dtype=np.int64)
        one_hot[np.arange(len(z)), element_idx] = 1

        total_charge = int(row["total_charge"])
        ts_class_id = int(row["ts_class_id"])
        condition = torch.tensor(condition_vector(total_charge, ts_class_id), dtype=torch.float32).view(1, CONDITION_NF)

        positions = {"R": item["r_pos"], "TS": item["ts_pos"], "P": item["p_pos"]}
        out: Dict[str, Any] = {}
        for frag_idx, frag in enumerate(("R", "TS", "P")):
            pos = torch.tensor(positions[frag], dtype=torch.float32)
            if self.center:
                pos = pos - pos.mean(dim=0, keepdim=True)
            out[f"size_{frag_idx}"] = torch.tensor(len(z), dtype=torch.int64)
            out[f"pos_{frag_idx}"] = pos
            out[f"one_hot_{frag_idx}"] = torch.tensor(one_hot, dtype=torch.int64)
            out[f"charge_{frag_idx}"] = torch.tensor(z.astype(np.int64)).view(-1, 1)
            out[f"mask_{frag_idx}"] = torch.zeros(len(z), dtype=torch.int64)
        out["condition"] = condition
        # Convenience metadata (kept on the sample for OAReactDiff slicing).
        out["reaction_id"] = str(row["reaction_id"])
        out["total_charge"] = torch.tensor(total_charge, dtype=torch.float32)
        out["ts_class_id"] = torch.tensor(ts_class_id, dtype=torch.int64)
        return out

    @staticmethod
    def collate_fn(batch: Sequence[Dict[str, Any]]):
        """Collate into the ``BaseDataset.collate_fn`` ``(representations, condition)`` format."""
        out = [{} for _ in range(3)]
        conditions = []
        for prop in batch[0].keys():
            if prop in ("condition", "reaction_id", "total_charge", "ts_class_id"):
                continue
            idx = int(prop.split("_")[-1])
            key = prop.rsplit("_", 1)[0]
            if key == "size":
                out[idx][key] = torch.tensor([int(x[prop]) for x in batch], dtype=torch.int64)
            elif key == "mask":
                out[idx][key] = torch.cat([
                    i * torch.ones(len(x[prop]), dtype=torch.int64) for i, x in enumerate(batch)
                ], dim=0)
            else:
                out[idx][key] = torch.cat([x[prop] for x in batch], dim=0)
        for x in batch:
            conditions.append(x["condition"])
        return out, torch.cat(conditions, dim=0)

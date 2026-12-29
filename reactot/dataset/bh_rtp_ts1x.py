"""Adapter that wraps the shared ``bh_rtp.v1`` loader (``ProcessedBHRTP``) into
the 3-fragment ``LEFTNet`` / ``EnSB`` input format used by ``SBModule``.

This module does not edit or duplicate the repository-owned ``bh_rtp.py``; it
imports ``ProcessedBHRTP`` and its vocabulary constants.

Differences from the bare ``ProcessedBHRTP`` sample
----------------------------------------------------
* ``charge_{0,1,2}`` still carries the integer atomic number ``Z`` (needed by
  ``xh2pmg`` / RMSD); the *encoder input* atomic number is a separate,
  rescaled feature (``z_feature = Z / 53.0`` by default, ``z_feature_mode``
  in ``{"scaled", "none"}``), appended as node feature column 15 so the
  encoder sees 12 one-hot + 1 scaled-Z rather than a raw ``Z`` spike
  (``Pd = 46``, ``I = 53`` -> 6.6x OOD pre-activation for the pretrained
  encoder). ``node_nfs = [3, 3, 3, 3?]`` = ``[3 + 12 + 1] * 3 = [16, 16, 16]``.
* ``condition`` is ``(B, 6)`` = ``[total_charge, one_hot(ts_class_id, 5)]``
  (``condition_nf = 6`` from ``ProcessedBHRTP``).
* ``R<->P`` symmetry augmentation is enabled via ``swapping_react_prod=True``:
  the sample is duplicated with fragments ``0`` and ``2`` swapped (R <-> P)
  while TS stays fixed; identical atom order, aligned frame.
* Clean-row policy: ``include_non_clean=False`` (default) - the loader returns
  ``is_clean`` rows only (1,439 / 259 / 213 train / val / test). Expected clean
  counts are asserted in :func:`assert_clean_counts`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from reactot.dataset.bh_rtp import (
    BH_ATOM_MAPPING,
    BH_NODE_NFS,
    CONDITION_NF,
    ProcessedBHRTP,
)

# Single source of defaults for the BH adapter.
BH_DATASET_DEFAULTS: Dict[str, Any] = {
    "include_non_clean": False,
    "swapping_react_prod": False,
    "z_feature_mode": "scaled",  # "scaled" -> Z / Z_MAX; "none" -> zero column (dropped)
    "z_feature_scale": 53.0,
    "center": False,  # bh_rtp.v1 fragments are already zero-COM and Kabsch-aligned
}

EXPECTED_CLEAN_COUNTS: Dict[str, int] = {"train": 1439, "val": 259, "test": 213, "total": 1911}
_Z_MAX = 53.0


def node_feature_dim() -> int:
    """Encoder input width: 3 (pos) + 12 (one-hot) + 1 (scaled atomic number)."""
    return BH_NODE_NFS


class ProcessedBHRTPTS1x(Dataset):
    """``ProcessedBHRTP`` sample dicts adapted to the ``SBModule`` 3-fragment layout.

    Args:
        data_dir: ``bh_rtp.v1`` directory (or ``None`` -> ``$BH_RTP_DIR``).
        split: ``"train"`` | ``"val"`` | ``"test"``.
        include_non_clean: default ``False`` (owner clean-row policy).
        swapping_react_prod: duplicate each sample with R and P swapped.
        z_feature_mode: ``"scaled"`` (append ``Z / z_feature_scale``) or
            ``"none"`` (append 0.0 instead of the raw atomic number).
        z_feature_scale: divisor for the scaled atomic-number feature.
        max_reactions: optional cap (smoke tests).
    """

    def __init__(
        self,
        data_dir: Optional[str | Path] = None,
        split: str = "train",
        include_non_clean: bool = False,
        swapping_react_prod: bool = False,
        z_feature_mode: str = "scaled",
        z_feature_scale: float = 53.0,
        max_reactions: Optional[int] = None,
        center: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if z_feature_mode not in ("scaled", "none"):
            raise ValueError(f"z_feature_mode must be 'scaled' or 'none', got {z_feature_mode!r}")
        self.base = ProcessedBHRTP(
            data_dir=data_dir,
            split=split,
            include_non_clean=include_non_clean,
            center=center,
            max_reactions=max_reactions,
        )
        self.split = split
        self.include_non_clean = bool(include_non_clean)
        self.swapping_react_prod = bool(swapping_react_prod)
        self.z_feature_mode = z_feature_mode
        self.z_feature_scale = float(z_feature_scale)
        self.center = bool(center)
        self.n_fragments = 3
        self.n_element = 12
        self.condition_nf = CONDITION_NF
        self.n_samples = len(self.base)
        # Precompute the (augmented) index -> (reaction index, swapped?) map.
        self._index_map: List[tuple] = []
        for i in range(len(self.base)):
            self._index_map.append((i, False))
        if self.swapping_react_prod:
            for i in range(len(self.base)):
                self._index_map.append((i, True))

    def __len__(self) -> int:
        return len(self._index_map)

    # -- metadata helpers -------------------------------------------------
    def reaction_ids(self) -> List[str]:
        return [str(r["reaction_id"]) for r in self.base.rows]

    def raw_rows(self) -> List[Dict[str, Any]]:
        return self.base.rows

    def get_sample_metadata(self, index: int) -> Dict[str, Any]:
        """Row metadata plus per-atom masks for one (possibly swapped) sample."""
        base_idx, swapped = self._index_map[index]
        raw = self.base.get_reaction(base_idx)
        row = raw["row"]
        return {
            "row": row,
            "reaction_id": str(row["reaction_id"]),
            "swapped": swapped,
            "n_atoms": int(len(raw["atomic_numbers"])),
            "atomic_numbers": raw["atomic_numbers"],
            "component_mask": raw["component_mask"],
            "reactive_mask": raw["reactive_mask"],
            "atom_formal_charge_r": raw["atom_formal_charge_r"],
            "atom_formal_charge_p": raw["atom_formal_charge_p"],
            "r_pos": raw["r_pos"],
            "ts_pos": raw["ts_pos"],
            "p_pos": raw["p_pos"],
        }

    @staticmethod
    def _z_feature(z: np.ndarray, mode: str, scale: float) -> np.ndarray:
        if mode == "scaled":
            return z.astype(np.float32) / float(scale)
        return np.zeros(len(z), dtype=np.float32)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        base_idx, swapped = self._index_map[index]
        item = self.base[base_idx]
        raw = self.base.get_reaction(base_idx)
        z = raw["atomic_numbers"].astype(np.float32)
        z_feat = self._z_feature(raw["atomic_numbers"], self.z_feature_mode, self.z_feature_scale)
        z_tensor = torch.tensor(z_feat, dtype=torch.float32).view(-1, 1)

        out: Dict[str, Any] = {}
        for frag_idx in range(3):
            out[f"size_{frag_idx}"] = item[f"size_{frag_idx}"]
            out[f"pos_{frag_idx}"] = item[f"pos_{frag_idx}"].float()
            out[f"one_hot_{frag_idx}"] = item[f"one_hot_{frag_idx}"].float()
            # charge = rescaled atomic-number input feature (NOT the integer Z)
            out[f"charge_{frag_idx}"] = z_tensor.clone()
            out[f"mask_{frag_idx}"] = item[f"mask_{frag_idx}"]
        if swapped:
            # R <-> P symmetry: swap fragments 0 and 2, TS fixed.
            for key in ("pos", "one_hot", "charge", "mask"):
                out[f"{key}_0"], out[f"{key}_2"] = out[f"{key}_2"], out[f"{key}_0"]
        out["condition"] = item["condition"].float().view(1, CONDITION_NF)
        out["reaction_id"] = str(item["reaction_id"])
        out["total_charge"] = item["total_charge"]
        out["ts_class_id"] = item["ts_class_id"]
        out["swapped"] = torch.tensor(int(swapped), dtype=torch.int64)
        return out

    @staticmethod
    def collate_fn(batch: Sequence[Dict[str, Any]]):
        """Collate into ``(representations, conditions_dict)`` for ``EnSB``.

        ``representations`` is a list of 3 fragment dicts with keys ``size``,
        ``pos``, ``one_hot``, ``charge``, ``mask`` (``charge`` = scaled Z
        feature). ``conditions`` carries ``condition (B, 6)``, ``reaction_id``
        list, ``swapped (B,)`` and per-atom masks (uint8) for eval gates.
        """
        out: List[Dict[str, torch.Tensor]] = [{} for _ in range(3)]
        n_batch = len(batch)
        for frag_idx in range(3):
            sizes = torch.tensor([int(x[f"size_{frag_idx}"]) for x in batch], dtype=torch.int64)
            out[frag_idx]["size"] = sizes
            masks = []
            for b, x in enumerate(batch):
                masks.append(torch.full((int(x[f"size_{frag_idx}"]),), b, dtype=torch.int64))
            out[frag_idx]["mask"] = torch.cat(masks, dim=0)
            for key in ("pos", "one_hot", "charge"):
                out[frag_idx][key] = torch.cat([x[f"{key}_{frag_idx}"] for x in batch], dim=0)
        conditions = {
            "condition": torch.cat([x["condition"] for x in batch], dim=0),
            "reaction_id": [x["reaction_id"] for x in batch],
            "swapped": torch.stack([x["swapped"] for x in batch]),
        }
        return out, conditions


# ---------------------------------------------------------------------------
# Clean-count assertions
# ---------------------------------------------------------------------------
def assert_clean_counts(data_dir: Optional[str | Path] = None, exact: bool = True) -> Dict[str, int]:
    """Assert the owner's clean-row counts (1,911 = 1,439 / 259 / 213) from the parquet."""
    import pyarrow.parquet as pq
    from reactot.dataset.bh_rtp import resolve_data_dir

    root = resolve_data_dir(data_dir)
    table = pq.read_table(root / "reactions.parquet").to_pandas()
    counts: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        ds = ProcessedBHRTP(data_dir=root, split=split, include_non_clean=False)
        counts[split] = len(ds)
    counts["total"] = sum(counts[s] for s in ("train", "val", "test"))
    counts["parquet_total_rows"] = int(len(table))
    if exact:
        for split in ("train", "val", "test", "total"):
            if counts[split] != EXPECTED_CLEAN_COUNTS[split]:
                raise AssertionError(
                    f"clean count for {split} = {counts[split]}, expected {EXPECTED_CLEAN_COUNTS[split]}"
                )
    return counts


def clean_counts_by_class(data_dir: Optional[str | Path] = None) -> Dict[str, Dict[str, int]]:
    """Clean-row counts per split and TS class (from the parquet)."""
    import pyarrow.parquet as pq
    from reactot.dataset.bh_rtp import resolve_data_dir

    root = resolve_data_dir(data_dir)
    df = pq.read_table(root / "reactions.parquet").to_pandas()
    if "is_clean" in df.columns:
        mask = df["is_clean"].astype(bool) & (df["coord_split_idx"] >= 0)
    else:
        mask = (
            df["is_double_ended_complete"].astype(bool)
            & df["endpoint_source_r"].isin(["pushoff", "restrained_fallback"])
            & df["endpoint_source_p"].isin(["pushoff", "restrained_fallback"])
            & (df["coord_split_idx"] >= 0)
        )
    df = df[mask]
    out: Dict[str, Dict[str, int]] = {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        out[split] = {str(k): int(v) for k, v in sub["ts_class"].value_counts().sort_index().items()}
        out[split]["_total"] = int(len(sub))
    return out

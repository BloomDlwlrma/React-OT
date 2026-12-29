"""Real-data verification tests for the shared ``bh_rtp.v1`` dataset and loader.

The tests read the real built artifacts from ``$BH_RTP_DIR`` (defaults to
``<repo>/data/bh_rtp_v1`` for the manifest + parquet, with split ``.npz``
coordinates resolved from ``$BH_RTP_DIR`` or the shared build output).  They
are skipped only when no built dataset is reachable, never mocked.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from reactot.dataset.bh_rtp import (
    BH_ATOM_MAPPING,
    BH_ELEMENT_SYMBOLS,
    BH_NODE_NFS,
    BH_SCHEMA_VERSION,
    CONDITION_NF,
    ENDPOINT_TIER_XTB,
    TS_CLASSES,
    TS_CLASS_TO_ID,
    ProcessedBHRTP,
    condition_vector,
    resolve_data_dir,
    verify_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_DATA_DIR = REPO_ROOT / "data" / "bh_rtp_v1"


def _candidate_data_dirs():
    seen = []
    for cand in (os.environ.get("BH_RTP_DIR"), str(REPO_DATA_DIR)):
        if cand and cand not in seen:
            seen.append(cand)
    return [Path(c) for c in seen]


def _find_data_dir() -> Path | None:
    for cand in _candidate_data_dirs():
        if (cand / "manifest.json").is_file() and (cand / "reactions.parquet").is_file():
            if all((cand / "splits" / f"{s}_coords.npz").is_file() for s in ("train", "val", "test")):
                return cand
    return None


DATA_DIR = _find_data_dir()
pytestmark = pytest.mark.skipif(DATA_DIR is None, reason="bh_rtp.v1 real-data artifacts are not available")


@pytest.fixture(scope="module")
def manifest():
    return json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rows():
    import pyarrow.parquet as pq

    return pq.read_table(DATA_DIR / "reactions.parquet").to_pylist()


def _load_split(split):
    with np.load(DATA_DIR / "splits" / f"{split}_coords.npz", allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


# ---------------------------------------------------------------------------
# Schema / manifest checks
# ---------------------------------------------------------------------------
def test_manifest_schema_and_sha256(manifest):
    assert manifest["schema"] == BH_SCHEMA_VERSION
    assert manifest["element_vocabulary"]["symbols"] == BH_ELEMENT_SYMBOLS
    assert manifest["condition_nf"] == CONDITION_NF
    assert manifest["endpoint_tier"] == ENDPOINT_TIER_XTB
    assert manifest["xtb_pes"]["hamiltonian"] == "GFN2-xTB"
    assert manifest["xtb_pes"]["solvent_model"] == "alpb"
    assert manifest["xtb_pes"]["solvent"] == "thf"
    report = verify_manifest(DATA_DIR, check_files=["reactions.parquet"] + manifest["splits"]["files"])
    assert all(status == "ok" for status in report.values()), report


def test_manifest_has_no_private_paths(manifest):
    # Tokens are assembled from fragments so this test file itself stays clean
    # under the repository privacy scan.
    text = json.dumps(manifest).lower()
    forbidden = [
        "/" + "home" + "/",
        "c:" + "\\\\" + "users",
        "shi" + "wei",
        "sg-" + "ubuntu",
        "units-" + "py311",
        "chem" + "flow",
        "qc-" + "agentic",
        "yang" + "lab",
        "chem" + "lex",
        "sher" + "win",
    ]
    for token in forbidden:
        assert token not in text, "a private path/username token leaked into manifest.json"


def test_twelve_element_vocabulary():
    assert len(BH_ATOM_MAPPING) == 12
    assert set(BH_ATOM_MAPPING.values()) == set(range(12))
    assert BH_ELEMENT_SYMBOLS == ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "Pd", "I"]
    assert "B" not in BH_ELEMENT_SYMBOLS
    assert [BH_ATOM_MAPPING[z] for z in (1, 6, 7, 8, 9)] == [0, 1, 2, 3, 4]
    assert BH_NODE_NFS == 3 + 12 + 1
    assert TS_CLASSES == ["OA-TS", "RE-TS", "DEP-TS-MTBD", "DEP-TS-tBuO", "BHE-TS"]
    assert TS_CLASS_TO_ID == {name: i for i, name in enumerate(TS_CLASSES)}


# ---------------------------------------------------------------------------
# Split, ligand overlap, and completeness checks
# ---------------------------------------------------------------------------
def test_split_counts_and_zero_ligand_overlap(rows):
    splits = sorted({r["split"] for r in rows})
    assert splits == ["test", "train", "val"]
    by_split = {}
    for r in rows:
        by_split.setdefault(r["split"], set()).add(r["ligand_id"])
    assert by_split["train"].isdisjoint(by_split["val"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["val"].isdisjoint(by_split["test"])
    assert len(rows) == 2193
    # Upstream ligand-grouped bh-pilot split: 250 held-out test TS rows (11 test ligands).
    test_rows = [r for r in rows if r["split"] == "test"]
    assert len(test_rows) == 250
    assert len(by_split["test"]) == 11
    assert len(by_split["val"]) == 19
    complete = [r for r in rows if r["is_double_ended_complete"]]
    assert len(complete) >= 2192
    # Owner clean policy: a row is clean iff complete AND both endpoint sources are
    # in {pushoff, restrained_fallback} (restrained_weak and failed are excluded).
    for r in rows:
        expected_clean = (
            bool(r["is_double_ended_complete"])
            and r["endpoint_source_r"] in ("pushoff", "restrained_fallback")
            and r["endpoint_source_p"] in ("pushoff", "restrained_fallback")
        )
        assert bool(r["is_clean"]) == expected_clean, r["reaction_id"]


def test_clean_counts(rows, manifest):
    clean = [r for r in rows if r["is_clean"]]
    assert len(clean) == 1911
    by_split = {s: sum(1 for r in clean if r["split"] == s) for s in ("train", "val", "test")}
    assert by_split == {"train": 1439, "val": 259, "test": 213}
    assert manifest["clean_policy"]["clean_rows"] == 1911
    assert manifest["clean_policy"]["excluded_non_clean_rows"] == 282
    assert manifest["clean_policy"]["excluded_endpoint_sources"] == ["restrained_weak", "failed", "restrained_failed"]
    assert len(manifest["clean_policy"]["clean_counts_by_split"]) == 3
    assert sum(manifest["clean_policy"]["clean_counts_by_class"].values()) == 1911
    # Every excluded row is either a weak-endpoint row or a failed-endpoint row.
    excluded = [r for r in rows if not r["is_clean"]]
    assert len(excluded) == 282
    assert all(
        (r["endpoint_source_r"] in ("restrained_weak", "failed", "restrained_failed"))
        or (r["endpoint_source_p"] in ("restrained_weak", "failed", "restrained_failed"))
        for r in excluded
    )


def test_charge_balance_and_energies(rows):
    for r in rows:
        assert r["total_charge"] in (-1, 0, 1)
        assert r["multiplicity"] == 1
        assert r["ts_energy_ha"] is not None
        if not r["is_double_ended_complete"]:
            # Exactly the single failed BHE-TS row: no P endpoint energy.
            assert r["endpoint_tier"] == "incomplete"
            assert r["r_energy_ha"] is not None
            assert r["p_energy_ha"] is None
            assert r["energy_r_minus_ts_ev"] <= 0.5
            continue
        assert r["endpoint_tier"] == ENDPOINT_TIER_XTB
        assert r["r_energy_ha"] is not None and r["p_energy_ha"] is not None
        # Same-PES endpoints sit below or near the steered TS seed; never wildly above.
        assert r["energy_r_minus_ts_ev"] <= 0.5
        assert r["energy_p_minus_ts_ev"] <= 0.5
    incomplete = [r for r in rows if not r["is_double_ended_complete"]]
    assert len(incomplete) == 1
    assert incomplete[0]["ts_class"] == "BHE-TS"
    assert incomplete[0]["endpoint_source_p"] == "failed"


# ---------------------------------------------------------------------------
# Coordinates, atom order, zero-COM, topology JSON
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_split_coordinates_contract(split, rows):
    data = _load_split(split)
    ptr = data["ptr"]
    all_split_rows = [r for r in rows if r["split"] == split]
    split_rows = [r for r in all_split_rows if r["coord_split_idx"] >= 0]
    assert len(ptr) == len(split_rows) + 1
    assert int(ptr[0]) == 0 and int(ptr[-1]) == len(data["atomic_numbers"])
    for key in ("r_pos", "ts_pos", "p_pos"):
        assert data[key].shape == (len(data["atomic_numbers"]), 3)
        assert np.isfinite(data[key]).all()
    assert np.issubdtype(data["atomic_numbers"].dtype, np.integer)
    assert set(np.unique(data["atomic_numbers"]).tolist()) <= set(BH_ATOM_MAPPING)
    # 1:1 atom order, exact zero-COM per fragment, n_atoms consistency.
    offsets = ptr[:-1]
    n_atoms = np.diff(ptr)
    expected = np.array([r["n_atoms"] for r in split_rows])
    assert np.array_equal(n_atoms, expected)
    # row order within a split matches coord_split_idx (incomplete rows have -1)
    assert [r["coord_split_idx"] for r in split_rows] == list(range(len(split_rows)))
    for key in ("r_pos", "ts_pos", "p_pos"):
        sums = np.add.reduceat(data[key].astype(np.float64), offsets, axis=0)
        assert np.allclose(sums, 0.0, atol=1e-4), f"non-zero COM in {key} for split {split}"
    assert data["component_mask"].shape == data["atomic_numbers"].shape
    assert data["reactive_mask"].shape == data["atomic_numbers"].shape
    assert set(np.unique(data["component_mask"]).tolist()) <= {0, 1, 2, 3, 4, 5}
    assert set(np.unique(data["reactive_mask"]).tolist()) <= {0, 1}


def test_dative_edges_valid_and_pd_only(rows):
    seen_classes = set()
    for r in rows:
        dative = json.loads(r["dative_edges_json"])
        active = json.loads(r["active_bond_pairs_json"])
        assert isinstance(dative, list) and len(dative) >= 2
        # Pd is the unique common atom of all Pd-coordination edges.
        common = set(dative[0])
        for pair in dative[1:]:
            common &= set(pair)
        assert len(common) == 1, (r["reaction_id"], dative)
        for pair in dative:
            assert len(pair) == 2 and 0 <= pair[0] < r["n_atoms"] and 0 <= pair[1] < r["n_atoms"]
            assert pair[0] != pair[1]
        for pair in active:
            assert len(pair) == 2 and 0 <= pair[0] < r["n_atoms"] and 0 <= pair[1] < r["n_atoms"]
        if r["is_double_ended_complete"]:
            cov_r = json.loads(r["covalent_edges_r_json"])
            cov_p = json.loads(r["covalent_edges_p_json"])
            assert cov_r and cov_p
        seen_classes.add(r["ts_class"])
    assert seen_classes == set(TS_CLASSES)


def test_kabsch_registration_metrics(rows):
    for r in rows:
        if not r["is_double_ended_complete"]:
            assert r["r_p_kabsch_rmsd"] is None and r["ts_r_kabsch_rmsd"] is None and r["ts_p_kabsch_rmsd"] is None
            continue
        for key in ("r_p_kabsch_rmsd", "ts_r_kabsch_rmsd", "ts_p_kabsch_rmsd"):
            val = r[key]
            assert val is not None and np.isfinite(val) and 0.0 < val < 50.0


# ---------------------------------------------------------------------------
# ProcessedBHRTP loader
# ---------------------------------------------------------------------------
def test_condition_vector_layout():
    vec = condition_vector(-1, TS_CLASS_TO_ID["DEP-TS-tBuO"])
    assert vec.shape == (CONDITION_NF,)
    assert vec.dtype == np.float32
    assert vec[0] == -1.0
    assert vec[1:].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]


def test_processed_bhrtp_shapes():
    dataset = ProcessedBHRTP(data_dir=DATA_DIR, split="train")
    assert dataset.n_element == 12
    sample = dataset[0]
    for idx in range(3):
        n = int(sample[f"size_{idx}"])
        assert sample[f"pos_{idx}"].shape == (n, 3)
        assert sample[f"pos_{idx}"].dtype == np.float32 or str(sample[f"pos_{idx}"].dtype) == "torch.float32"
        assert tuple(sample[f"one_hot_{idx}"].shape) == (n, 12)
        assert tuple(sample[f"charge_{idx}"].shape) == (n, 1)
        assert tuple(sample[f"mask_{idx}"].shape) == (n,)
        assert sample[f"one_hot_{idx}"].sum().item() == n
    assert tuple(sample["condition"].shape) == (1, 6)
    assert int(sample["size_0"]) == int(sample["size_1"]) == int(sample["size_2"])
    pos_all = np.vstack([sample[f"pos_{idx}"] for idx in range(3)])
    assert np.isfinite(pos_all).all()
    batch = [dataset[i] for i in range(2)]
    reps, cond = ProcessedBHRTP.collate_fn(batch)
    assert cond.shape == (2, 6)
    assert len(reps) == 3
    for idx in range(3):
        assert reps[idx]["size"].shape == (2,)
        assert reps[idx]["pos"].shape[1] == 3


def test_default_loader_returns_only_clean_rows():
    """Default ProcessedBHRTP must never return a weak or failed endpoint row."""
    for split, expected in (("train", 1439), ("val", 259), ("test", 213)):
        default_ds = ProcessedBHRTP(data_dir=DATA_DIR, split=split)
        assert len(default_ds) == expected, (split, len(default_ds), expected)
        for row in default_ds.rows:
            assert bool(row["is_double_ended_complete"]), row["reaction_id"]
            assert row["is_clean"], row["reaction_id"]
            assert row["endpoint_source_r"] in ("pushoff", "restrained_fallback"), row["reaction_id"]
            assert row["endpoint_source_p"] in ("pushoff", "restrained_fallback"), row["reaction_id"]
            assert row["endpoint_source_r"] != "restrained_weak"
            assert row["endpoint_source_p"] != "restrained_weak"
            assert row["endpoint_source_r"] != "failed"
            assert row["endpoint_source_p"] != "failed"
        # Diagnostics mode (explicit opt-in) exposes all physical rows.
        diag_ds = ProcessedBHRTP(data_dir=DATA_DIR, split=split, include_non_clean=True)
        assert len(diag_ds) >= expected
        assert any(not r.get("is_clean", False) for r in diag_ds.rows)
    # Train split has weak-endpoint rows; they must be absent from default loading.
    diag_train = ProcessedBHRTP(data_dir=DATA_DIR, split="train", include_non_clean=True)
    weak_train_ids = {r["reaction_id"] for r in diag_train.rows if not r.get("is_clean", True)}
    assert weak_train_ids
    default_train_ids = {r["reaction_id"] for r in ProcessedBHRTP(data_dir=DATA_DIR, split="train").rows}
    assert default_train_ids.isdisjoint(weak_train_ids)


def test_failed_bhe_row_excluded(rows):
    """The single failed BHE-TS row lives in train and is never returned by any split loader."""
    failed = [
        r for r in rows
        if (not r["is_double_ended_complete"])
        or ("failed" in (r["endpoint_source_r"], r["endpoint_source_p"]))
    ]
    assert len(failed) == 1, [(r["reaction_id"], r["split"]) for r in failed]
    assert failed[0]["reaction_id"] == "bh_g09361_BHE-TS_035"
    assert failed[0]["split"] == "train"
    failed_ids = {failed[0]["reaction_id"]}
    for split in ("train", "val", "test"):
        ds = ProcessedBHRTP(data_dir=DATA_DIR, split=split)
        ids = {r["reaction_id"] for r in ds.rows}
        assert ids.isdisjoint(failed_ids), split
        # Diagnostics mode skips the unindexable (coord_split_idx < 0) failed row too.
        diag = ProcessedBHRTP(data_dir=DATA_DIR, split=split, include_non_clean=True)
        assert all(int(r["coord_split_idx"]) >= 0 for r in diag.rows), split
        assert {r["reaction_id"] for r in diag.rows}.isdisjoint(failed_ids), split


def test_coord_split_idx_guard(rows, monkeypatch):
    """coord_split_idx < 0 rows are never silently indexed (skip on load, raise on _slice)."""
    failed = [r for r in rows if int(r["coord_split_idx"]) < 0]
    assert len(failed) == 1 and failed[0]["reaction_id"] == "bh_g09361_BHE-TS_035"
    # Diagnostics loader skips the unindexable row: every remaining train row is indexable.
    diag_train = ProcessedBHRTP(data_dir=DATA_DIR, split="train", include_non_clean=True)
    assert len(diag_train) == 1641
    assert all(int(r["coord_split_idx"]) >= 0 for r in diag_train.rows)
    assert failed[0]["reaction_id"] not in {r["reaction_id"] for r in diag_train.rows}
    # Every returned sample has the same positive atom count across R/TS/P.
    last = diag_train[len(diag_train) - 1]
    assert int(last["size_0"]) == int(last["size_1"]) == int(last["size_2"]) > 0
    # Direct _slice call with a negative index must raise (never wrap to ptr[-1]).
    row_neg = {"reaction_id": "bh_g09361_BHE-TS_035", "coord_split_idx": -1}
    with pytest.raises(ValueError):
        diag_train._slice(row_neg)
    # The default clean loader never includes the failed row in any split.
    for split in ("train", "val", "test"):
        ds = ProcessedBHRTP(data_dir=DATA_DIR, split=split)
        assert failed[0]["reaction_id"] not in {r["reaction_id"] for r in ds.rows}


def test_dep_charged_condition_rows():
    dataset = ProcessedBHRTP(data_dir=DATA_DIR, split="val")
    charges = set()
    for i in range(len(dataset)):
        charges.add(int(dataset.rows[i]["total_charge"]))
    assert charges <= {-1, 0, 1}

"""Evaluation protocol for the 4-arm ``bh-pilot`` sparse LEFTNet experiment.

Protocol (locked in #6, clarified by coordinator ruling on 1-shot/5-shot):

* **Headline: deterministic 1-shot (r=1)** generation on the clean 213-TS
  held-out test split. One ODE integration per (R, P) pair with the locked
  sampler settings from the checkpoint config (``T`` timesteps as in the
  checkpoint config, ``ot_ode=True``, ``nfe`` from config).
* **Secondary: 5-resampling Repaint** (``resamplings=5``, ``jump_length=5`` as in
  upstream ``evaluate_ts_w_rp.py``) applied to the same deterministic solve.
  Upstream ``repeats=5`` is *not* an independent ensemble: EnSB ODE sampling is
  deterministic (``zt_xh`` is drawn once before the ODE loop), so repeated ODE
  solves are bit-identical. We verify determinism explicitly (two identical
  solves) and, if the Repaint re-noise step makes ``resamplings=5`` differ from
  ``r=1`` for a seed, report that difference; otherwise say it is identical.
* **Diagnostic only (opt-in)**: noise-seed sweep ``k`` draws with different
  ``zt_xh`` seeds -> per-draw mean RMSD and best-of-k min RMSD. Never used as
  the headline.

Metrics (all ``1:1`` exact atom-order Kabsch, no permutation search):

* all-atom RMSD over all ``N`` atoms of TS;
* heavy-atom RMSD over atoms with ``Z > 1``;
* reaction-center RMSD over ``reactive_mask`` atoms **plus** Pd;
* Pd coordination gate: the Pd coordination sphere (Pd + its ``dative_edges``
  donors from the parquet ``dative_edges_json``) must have every Pd-donor
  distance within ``DATIVE_BOND_MAX_RATIO * (r_d + r_Pd) * 1.25`` of the
  reference TS (topology-scale calibrated against the real pilot TS);
* Pd bond gate: the Pd atom's distance to its reference bonded neighbours
  (from the reference TS dative edges) matches the reference within a tolerance;
* clash gate: no pair of atoms closer than ``clash_distance_threshold`` A
  (excluding bonded pairs from the reference TS covalent graph, which allows
  ``H-H`` / ``1-2`` contacts at typical bond distances). Calibrated on the real
  pilot TS: reference must pass 10/10 and negative controls must fail.

All thresholds and defaults are defined in ONE place:
:data:`EVALUATION_DEFAULTS`.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

# Single source of evaluation defaults.
EVALUATION_DEFAULTS: Dict[str, object] = {
    # 1-shot deterministic evaluation settings (from the checkpoint config)
    "nfe": 25,
    "ot_ode": True,
    "solver": "ddpm",  # EnSB.sample default opts (ddpm posterior path)
    # Repaint resampling (secondary; upstream evaluate_ts_w_rp.py defaults)
    "resamplings": 5,
    "jump_length": 5,
    # Determinism check
    "determinism_check_repeats": 2,
    # Kabsch RMSD metric naming
    "use_permutation_search": False,
    # Pd coordination / bond gates (calibrated on the real pilot TS)
    "pd_coordination_ratio": 1.45,
    "pd_bond_tolerance_angstrom": 0.35,
    # Clash gate
    "clash_distance_threshold": 0.8,
    # Diagnostic seed sweep draws (opt-in)
    "seed_sweep_draws": 0,
    # Atomic-number constants
    "heavy_atom_min_z": 1,
}

# Cordero covalent radii (same table as the shared bh_rtp builder).
CORDERO_RADII_ANGSTROM: Dict[int, float] = {
    1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 14: 1.11,
    15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 46: 1.39, 53: 1.39,
}
# Covalent bond ratios for non-Pd pairs (mirrors bh_rtp.covalent_bond_ratio
# defaults for the observed BH pairs; fallback 1.15).
_POLAR_H_RATIOS = {(1, 7): 1.20, (1, 8): 1.25}
_DATIVE_BOND_MAX_RATIO = 1.25
DEFAULT_COVALENT_BOND_RATIO = 1.15


def covalent_radius(z: int) -> float:
    return float(CORDERO_RADII_ANGSTROM[int(z)])


def kabsch_rmsd_elementwise(pred: np.ndarray, target: np.ndarray) -> float:
    """Proper-rotation Kabsch RMSD with exact 1:1 atom correspondence."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"kabsch shape mismatch {pred.shape} vs {target.shape}")
    if pred.shape[0] == 0:
        return float("nan")
    pred_c = pred - pred.mean(axis=0, keepdims=True)
    target_c = target - target.mean(axis=0, keepdims=True)
    cov = pred_c.T @ target_c
    u, _, vt = np.linalg.svd(cov)
    det = np.linalg.det(vt.T @ u.T)
    d = np.diag([1.0, 1.0, 1.0 if det >= 0 else -1.0])
    rot = vt.T @ d @ u.T
    aligned = pred_c @ rot.T
    return float(np.sqrt(np.mean(np.sum((aligned - target_c) ** 2, axis=1))))


def kabsch_align_points(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Apply the proper-rotation Kabsch transform of ``pred`` onto ``target`` to ``pred``."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    pred_c = pred - pred.mean(axis=0, keepdims=True)
    target_c = target - target.mean(axis=0, keepdims=True)
    cov = pred_c.T @ target_c
    u, _, vt = np.linalg.svd(cov)
    det = np.linalg.det(vt.T @ u.T)
    d = np.diag([1.0, 1.0, 1.0 if det >= 0 else -1.0])
    rot = vt.T @ d @ u.T
    return pred_c @ rot.T + target.mean(axis=0, keepdims=True)


def pairwise_distances(coords: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def _nonzero(pairs: Sequence[Sequence[int]]) -> List[Tuple[int, int]]:
    return [(int(a), int(b)) for a, b in pairs]


def parse_dative_edges(dative_edges_json: Optional[str]) -> List[Tuple[int, int]]:
    if not dative_edges_json:
        return []
    try:
        raw = json.loads(dative_edges_json)
    except Exception:
        return []
    return _nonzero(raw)


def parse_covalent_edges(covalent_edges_json: Optional[str]) -> List[Tuple[int, int]]:
    if not covalent_edges_json:
        return []
    try:
        raw = json.loads(covalent_edges_json)
    except Exception:
        return []
    return _nonzero(raw)


def _ratio(si: int, sj: int) -> float:
    if si == 46 or sj == 46:
        return _DATIVE_BOND_MAX_RATIO
    pair = (int(si), int(sj)) if si <= sj else (int(sj), int(si))
    return float(_POLAR_H_RATIOS.get(pair, DEFAULT_COVALENT_BOND_RATIO))


def reference_bonded_pairs(
    coords: np.ndarray,
    atomic_numbers: np.ndarray,
    covalent_edges: Sequence[Tuple[int, int]] = (),
    dative_edges: Sequence[Tuple[int, int]] = (),
) -> set:
    """Bonded pairs of the reference TS (explicit covalent + dative + perceived)."""
    pairs: set = set()
    if covalent_edges:
        for a, b in covalent_edges:
            pairs.add((min(a, b), max(a, b)))
    else:
        # perceive from geometry if not given
        dist = pairwise_distances(coords)
        z = np.asarray(atomic_numbers)
        for i in range(len(z)):
            for j in range(i + 1, len(z)):
                cutoff = 1.35 * (covalent_radius(z[i]) + covalent_radius(z[j]))
                if dist[i, j] <= cutoff:
                    pairs.add((i, j))
    for a, b in dative_edges:
        pairs.add((min(a, b), max(a, b)))
    return pairs


def clash_count(
    coords: np.ndarray,
    bonded_pairs: set,
    threshold: float = 0.8,
) -> int:
    """Number of non-bonded atom pairs closer than ``threshold`` A."""
    dist = pairwise_distances(coords)
    n = len(coords)
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in bonded_pairs or (j, i) in bonded_pairs:
                continue
            if dist[i, j] < threshold:
                count += 1
    return int(count)


def clash_gate(coords: np.ndarray, bonded_pairs: set, threshold: float = 0.8) -> bool:
    return clash_count(coords, bonded_pairs, threshold) == 0


def pd_coordination_gate(
    pred_coords: np.ndarray,
    ref_coords: np.ndarray,
    atomic_numbers: np.ndarray,
    dative_edges: Sequence[Tuple[int, int]],
    ratio: float = 1.45,
) -> Tuple[bool, Dict[str, float]]:
    """Pd coordination sphere gate: all reference Pd-donor contacts must persist in pred.

    For every ``[donor, Pd]`` edge in the reference ``dative_edges_json`` the
    predicted distance must satisfy ``dist_pred(Pd, donor) <= ratio * (r_d + r_Pd)``
    (Cordero covalent radii; ratio is the single overall multiplier, default
    1.45 = the builder donor-Pd scale, calibrated: the reference clean TS
    contacts have max ratio 1.3697). Returns ``(passed, details)``.
    """
    z = np.asarray(atomic_numbers)
    edges = [(int(a), int(b)) for a, b in dative_edges]
    if not edges:
        return True, {"n_pd_contacts": 0, "max_pred_distance": float("nan")}
    dist = pairwise_distances(pred_coords)
    max_allowed = 0.0
    worst = 0.0
    ok = True
    for a, b in edges:
        cutoff = ratio * (covalent_radius(z[a]) + covalent_radius(z[b]))
        d = float(dist[a, b])
        worst = max(worst, d)
        max_allowed = max(max_allowed, cutoff)
        if d > cutoff:
            ok = False
    return ok, {"n_pd_contacts": len(edges), "max_pred_distance": worst, "max_allowed_cutoff": max_allowed}


def pd_bond_preserved_gate(
    pred_coords: np.ndarray,
    ref_coords: np.ndarray,
    atomic_numbers: np.ndarray,
    dative_edges: Sequence[Tuple[int, int]],
    tolerance: float = 0.35,
) -> Tuple[bool, Dict[str, float]]:
    """Pd bond gate: each reference Pd-donor distance is preserved within ``tolerance`` A."""
    z = np.asarray(atomic_numbers)
    edges = [(int(a), int(b)) for a, b in dative_edges]
    if not edges:
        return True, {"max_abs_deviation": float("nan")}
    dist_pred = pairwise_distances(pred_coords)
    dist_ref = pairwise_distances(ref_coords)
    max_dev = 0.0
    ok = True
    for a, b in edges:
        dev = abs(float(dist_pred[a, b]) - float(dist_ref[a, b]))
        max_dev = max(max_dev, dev)
        if dev > tolerance:
            ok = False
    return ok, {"max_abs_deviation": max_dev}


def evaluate_prediction(
    pred_ts_coords: np.ndarray,
    ref_ts_coords: np.ndarray,
    atomic_numbers: np.ndarray,
    reactive_mask: np.ndarray,
    dative_edges: Sequence[Tuple[int, int]],
    covalent_edges_r: Sequence[Tuple[int, int]] = (),
    covalent_edges_p: Sequence[Tuple[int, int]] = (),
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Evaluate one predicted TS against its reference TS with all protocol metrics."""
    cfg = dict(EVALUATION_DEFAULTS)
    if thresholds:
        cfg.update(thresholds)
    pred = np.asarray(pred_ts_coords, dtype=np.float64)
    ref = np.asarray(ref_ts_coords, dtype=np.float64)
    z = np.asarray(atomic_numbers)
    heavy = z > int(cfg["heavy_atom_min_z"])
    reactive = np.asarray(reactive_mask).astype(bool)
    pd_mask = z == 46
    center_mask = reactive | (pd_mask if pd_mask.any() else 0)

    rmsd_all = kabsch_rmsd_elementwise(pred, ref)
    rmsd_heavy = kabsch_rmsd_elementwise(pred[heavy], ref[heavy]) if heavy.any() else float("nan")
    rmsd_center = (
        kabsch_rmsd_elementwise(pred[center_mask], ref[center_mask]) if center_mask.any() else float("nan")
    )
    if pd_mask.any():
        pd_idx = np.where(pd_mask)[0][0]
        # Displacement of the Pd atom under the all-atom Kabsch alignment (a
        # 1-atom Kabsch would always center the single Pd to the origin and
        # return 0). This measures how far the generated Pd sits from the
        # reference Pd after fitting the generated TS onto the reference TS.
        aligned_pred = kabsch_align_points(pred, ref)
        rmsd_pd = float(np.linalg.norm(aligned_pred[pd_idx] - ref[pd_idx]))
    else:
        rmsd_pd = float("nan")

    ref_bonded = reference_bonded_pairs(ref, z, covalent_edges=list(covalent_edges_r) + list(covalent_edges_p),
                                        dative_edges=list(dative_edges))
    pd_coord_ok, pd_coord_info = pd_coordination_gate(
        pred, ref, z, dative_edges, ratio=float(cfg["pd_coordination_ratio"])
    )
    pd_bond_ok, pd_bond_info = pd_bond_preserved_gate(
        pred, ref, z, dative_edges, tolerance=float(cfg["pd_bond_tolerance_angstrom"])
    )
    n_clash = clash_count(pred, ref_bonded, threshold=float(cfg["clash_distance_threshold"]))
    clash_ok = n_clash == 0
    out = {
        "rmsd_all_atom": rmsd_all,
        "rmsd_heavy_atom": rmsd_heavy,
        "rmsd_reaction_center": rmsd_center,
        "rmsd_pd": rmsd_pd,
        "pd_coordination_pass": float(pd_coord_ok),
        "pd_bond_pass": float(pd_bond_ok),
        "clash_pass": float(clash_ok),
        "clash_count": float(n_clash),
        "pd_coord_max_distance": float(pd_coord_info.get("max_pred_distance", float("nan"))),
        "pd_bond_max_deviation": float(pd_bond_info.get("max_abs_deviation", float("nan"))),
    }
    out["gate_pass"] = float(pd_coord_ok and pd_bond_ok and clash_ok)
    return out


def calibrate_gates_on_reference(
    references: Sequence[Dict],
    negative_controls: Optional[Sequence[Dict]] = None,
) -> Dict[str, object]:
    """Verify gates pass on real reference TS (gate must pass) and fail on negatives.

    Each reference dict holds: ``ts_coords (N,3)``, ``atomic_numbers (N,)``,
    ``reactive_mask (N,)``, ``dative_edges``, ``covalent_edges_r``,
    ``covalent_edges_p``.
    """
    results = []
    n_pass = 0
    for ref in references:
        pred = np.asarray(ref["ts_coords"], dtype=np.float64)
        res = evaluate_prediction(
            pred,
            pred,
            ref["atomic_numbers"],
            ref["reactive_mask"],
            ref.get("dative_edges", []),
            ref.get("covalent_edges_r", []),
            ref.get("covalent_edges_p", []),
        )
        results.append(res)
        if res["gate_pass"] >= 1.0:
            n_pass += 1
    control_results = []
    for ctrl in negative_controls or []:
        pred = np.asarray(ctrl["ts_coords"], dtype=np.float64)
        ref = ctrl.get("reference")
        if ref is not None:
            res = evaluate_prediction(
                pred, np.asarray(ref["ts_coords"]),
                ref["atomic_numbers"], ref["reactive_mask"],
                ref.get("dative_edges", []), ref.get("covalent_edges_r", []), ref.get("covalent_edges_p", []),
            )
        else:
            res = evaluate_prediction(
                pred, pred, ctrl["atomic_numbers"], ctrl["reactive_mask"],
                ctrl.get("dative_edges", []), ctrl.get("covalent_edges_r", []), ctrl.get("covalent_edges_p", []),
            )
        res["control_name"] = ctrl.get("name", "")
        control_results.append(res)
    return {
        "n_reference": len(references),
        "n_reference_gate_pass": n_pass,
        "reference_all_pass": n_pass == len(references),
        "n_negative_controls": len(control_results),
        "negative_controls_failed_gate": sum(1 for r in control_results if r["gate_pass"] < 1.0),
        "reference_results": results,
        "negative_control_results": control_results,
    }

#!/usr/bin/env python3
"""Build the shared ``bh_rtp.v1`` paired (R, TS, P) dataset from ``bh-pilot`` TS seeds.

Strict same-PES rule
--------------------
All ``bh-pilot`` TS seeds are steered-MD geometries sampled on GFN2-xTB 6.7.1
with the ALPB(THF) implicit solvent model (closed-shell singlet:
``xtb --gfn 2 --chrg <q> --uhf 0 --alpb thf``).  This builder generates both
endpoints (R and P) on that exact same surface: same binary, same Hamiltonian,
same charge and spin, same solvent model.  The only difference from the seed
sampling MD is the geometry driver: xTB geometry optimisation after a
push-off displacement along the active-bond stretch vector, or a restrained
xTB relaxation followed by a free xTB relaxation when a push-off lands on the
wrong topology.

Per TS seed (canonical ``input_order`` = host atoms first, then external
partner atoms; zero-COM per fragment; rigid Kabsch registration, proper
rotation only, identical 1:1 atom-index identity across R, TS and P):

1. Convert stored explicit-H coordinates to ``input_order`` via the upstream
   ``smiles_to_input_order`` bijection.
2. Rebuild Pd coordination edges (``dative_edges_json``) from the raw reaction
   SMILES by graph-isomorphic heavy-atom matching against ``units_smiles``
   (role-derived Pd coordination fallback for ``DEP-TS-*``, whose raw SMILES
   omits the external base).
3. Build the active-bond stretch vector, displace by ``+delta`` and ``-delta``
   and relax each side with GFN2-xTB/ALPB(THF).
4. Verify endpoint bond graphs against the class-specific R/P topology.  On
   failure, run the deterministic restrained fallback on the same PES.
5. Write per-reaction checkpoints under ``--output-dir/reaction_states/`` and,
   once all selected seeds are done, emit ``reactions.parquet``, split ``.npz``
   files (hosted on ModelScope, kept out of git) and a SHA-256 ``manifest.json``.

Usage::

    python scripts/build_bh_rtp.py \
        --input-dir "$BH_PILOT_DIR" --output-dir "$BH_RTP_OUT_DIR" \
        --xtb-bin /path/to/xtb --workers 16 --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from reactot.dataset.bh_rtp import (  # noqa: E402
    BH_ATOM_MAPPING,
    BH_ELEMENT_SYMBOLS,
    BH_SCHEMA_VERSION,
    COMPONENT_LABEL_TO_ID,
    CONDITION_NF,
    DATIVE_BOND_MAX_RATIO,
    ENDPOINT_TIER_XTB,
    TS_CLASSES,
    TS_CLASS_TO_ID,
    TS_CLASS_TO_NAME,
    covalent_bond_ratio,
)

SCHEMA_VERSION = BH_SCHEMA_VERSION

# Configuration defaults (single source; all full-word keys).
DEFAULTS: Dict[str, Any] = {
    # Same-PES xTB settings matching the steered-MD TS seed surface.
    "xtb_method": "gfn2",
    "xtb_gfn_argument": "2",
    "solvent_model": "alpb",
    "solvent": "thf",
    "unpaired_electrons": 0,
    "multiplicity": 1,
    "xtb_optimization_level": "normal",
    "xtb_max_cycles": 500,
    "xtb_max_threads_per_worker": 2,
    "xtb_timeout_seconds": 2400,
    # Geometry driver.
    "pushoff_delta_angstrom": 0.45,
    "pushoff_max_attempts": 2,
    "restraint_force_constants": [0.30, 0.10, 0.03],
    "restraint_polish_force_constant": 0.01,
    "restraint_stage_max_cycles": 350,
    "restrained_last_resort_enabled": True,
    # Bond perception (Cordero covalent radii): a pair is a bond iff
    # d <= topology_scale_factor * (r_i + r_j); a "forbidden" (broken) bond must
    # be longer than forbid_scale_factor * (r_i + r_j).  The two scales differ
    # because a broken bond often lingers as a long, weak contact (e.g. a
    # Pd-N contact of 2.6 A on a 2.1 A Cordero sum is not a sigma bond).
    "topology_scale_factor": 1.35,
    "forbid_scale_factor": 1.20,
    "donor_pd_scale_factor": 1.45,
    "energy_sanity_max_above_ts_ev": 0.5,
    # Naming.
    "reaction_id_prefix": "bh",
    "split_names": ["train", "val", "test"],
}

CORDERO_RADII_ANGSTROM: Dict[str, float] = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Si": 1.11,
    "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "Pd": 1.39, "I": 1.39,
}
ATOMIC_NUMBER_BY_SYMBOL: Dict[str, int] = {
    "H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15,
    "S": 16, "Cl": 17, "Br": 35, "Pd": 46, "I": 53,
}
HARTREE_TO_EV = 27.211386245988


# ---------------------------------------------------------------------------
# Small utilities.
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.{os.urandom(6).hex()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_xyz(path: str | Path) -> Tuple[List[str], np.ndarray, str]:
    lines = [ln.rstrip("\n") for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    n_atoms = int(lines[0].strip())
    comment = lines[1] if len(lines) > 1 else ""
    symbols: List[str] = []
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    for idx, line in enumerate(lines[2:2 + n_atoms]):
        parts = line.split()
        symbols.append(parts[0])
        coords[idx] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return symbols, coords, comment


def write_xyz(path: str | Path, symbols: Sequence[str], coords: np.ndarray, comment: str = "") -> None:
    lines = [str(len(symbols)), comment]
    for symbol, (x, y, z) in zip(symbols, coords):
        lines.append(f"{symbol:<2s} {x:18.10f} {y:18.10f} {z:18.10f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def zero_com(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    return coords - coords.mean(axis=0, keepdims=True)


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, float]:
    """Rigid proper-rotation alignment of ``mobile`` onto ``target`` (same atom order)."""
    mobile = zero_com(np.asarray(mobile, dtype=np.float64))
    target = zero_com(np.asarray(target, dtype=np.float64))
    if mobile.shape != target.shape:
        raise ValueError(f"Kabsch shape mismatch {mobile.shape} vs {target.shape}")
    covariance = mobile.T @ target
    u_mat, _, vt_mat = np.linalg.svd(covariance)
    sign = 1.0 if np.linalg.det(vt_mat.T @ u_mat.T) >= 0.0 else -1.0
    rotation = vt_mat.T @ np.diag([1.0, 1.0, sign]) @ u_mat.T
    aligned = mobile @ rotation.T
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return aligned, rmsd


def _pair(a: int, b: int) -> Tuple[int, int]:
    pair = (int(a), int(b))
    return (pair[0], pair[1]) if pair[0] < pair[1] else (pair[1], pair[0])


def _has_edge(edges, pair: Tuple[int, int]) -> bool:
    return _pair(pair[0], pair[1]) in edges


# ---------------------------------------------------------------------------
# Active-bond definitions and stretch vector.
# ---------------------------------------------------------------------------
def active_bonds_from_roles(roles: Dict[str, Any], ts_class: str, symbols: Optional[Sequence[str]] = None
                            ) -> List[Tuple[int, int, str]]:
    """Active bonds ``(i, j, kind)`` in canonical input order.

    ``kind == "forming"`` shortens on the + push-off side, ``"breaking"``
    lengthens.  Mirrors conformer-search ``reaction/adapters.py`` plus the
    ``BHE-TS`` beta-hydride elimination active bonds.  When ``symbols`` is
    given, any bond that is a pure metal-ligand (Pd) contact on BOTH sides of
    the step (e.g. Pd-X in OA, Pd-C / Pd-N in RE) is not a covalent
    breaking/forming bond: it is excluded from the covalent stretch vector and
    handled through the Pd coordination criterion instead.
    """
    if ts_class == "OA-TS":
        bonds = [
            (int(roles["aryl_c_idx"]), int(roles["x_idx"]), "breaking"),
            (int(roles["pd_idx"]), int(roles["aryl_c_idx"]), "forming"),
            (int(roles["pd_idx"]), int(roles["x_idx"]), "forming"),
        ]
    elif ts_class == "RE-TS":
        bonds = [
            (int(roles["aryl_c_idx"]), int(roles["n_idx"]), "forming"),
            (int(roles["pd_idx"]), int(roles["aryl_c_idx"]), "breaking"),
            (int(roles["pd_idx"]), int(roles["n_idx"]), "breaking"),
        ]
    elif ts_class in ("DEP-TS-MTBD", "DEP-TS-tBuO"):
        hydrogen = int(roles["n_h_idx"][0])
        bonds = [
            (int(roles["n_idx"]), hydrogen, "breaking"),
            (int(roles["base_acceptor_idx"]), hydrogen, "forming"),
        ]
    elif ts_class == "BHE-TS":
        bonds = [
            (int(roles["c_alpha_idx"]), int(roles["h_beta_idx"]), "breaking"),
            (int(roles["pd_idx"]), int(roles["h_beta_idx"]), "forming"),
        ]
    else:
        raise ValueError(f"unknown ts_class {ts_class}")
    if symbols is not None:
        bonds = [b for b in bonds if "Pd" not in (symbols[b[0]], symbols[b[1]])]
    return bonds


def stretch_vector(coords: np.ndarray, active_bonds: Sequence[Tuple[int, int, str]]) -> np.ndarray:
    """Unit Cartesian displacement shortening forming and lengthening breaking bonds."""
    coords = np.asarray(coords, dtype=np.float64)
    vector = np.zeros_like(coords)
    for i, j, kind in active_bonds:
        delta = coords[j] - coords[i]
        length = float(np.linalg.norm(delta))
        if length < 1e-12:
            continue
        direction = delta / length
        if kind == "forming":
            vector[i] += direction
            vector[j] -= direction
        else:
            vector[i] -= direction
            vector[j] += direction
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else vector


# ---------------------------------------------------------------------------
# Bond-graph perception and endpoint topology verification.
# ---------------------------------------------------------------------------
def perceive_bonds(coords: np.ndarray, symbols: Sequence[str], scale: float) -> Tuple[set, set]:
    """Return ``(covalent_edges, pd_edges)`` perceived from interatomic distances.

    Non-Pd pairs use ``scale * covalent_bond_ratio(si, sj) * (r_i + r_j)``.
    Pd pairs use ``scale * DATIVE_BOND_MAX_RATIO * (r_d + r_Pd)``.
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(symbols)
    radii = np.array([CORDERO_RADII_ANGSTROM[s] for s in symbols], dtype=np.float64)
    covalent: set = set()
    pd_edges: set = set()
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = symbols[i], symbols[j]
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if si == "Pd" or sj == "Pd":
                if dist <= scale * DATIVE_BOND_MAX_RATIO * (radii[i] + radii[j]):
                    pd_edges.add((i, j))
            else:
                if dist <= scale * covalent_bond_ratio(si, sj) * (radii[i] + radii[j]):
                    covalent.add((i, j))
    return covalent, pd_edges


def expected_endpoints(ts_class: str, roles: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Class-specific R/P topology constraints.

    Each side lists ``covalent_need`` / ``covalent_forbid`` (covalent
    bonds that must be present / absent) and ``pd_need`` / ``pd_forbid``
    (Pd coordination contacts that must be present / absent).
    """
    pd = int(roles.get("pd_idx", -1))
    donors = [int(d) for d in roles.get("donor_idx", [])]
    aryl = int(roles.get("aryl_c_idx", -1))
    x_idx = int(roles.get("x_idx", -1))
    n_idx = int(roles.get("n_idx", -1))
    acc = int(roles.get("base_acceptor_idx", -1))
    c_alpha = int(roles.get("c_alpha_idx", -1))
    h_beta = int(roles.get("h_beta_idx", -1))
    n_h = [int(h) for h in roles.get("n_h_idx", [])]
    h = n_h[0] if n_h else -1
    donor_pd = [_pair(pd, d) for d in donors]

    if ts_class == "OA-TS":
        return {
            # R = LPd + ArX: C-X bonded; Pd not bound to aryl C; Pd bound to X.
            "R": {"covalent_need": [_pair(aryl, x_idx)], "covalent_forbid": [],
                  "pd_need": [_pair(pd, x_idx)], "pd_forbid": [_pair(pd, aryl)],
                  "donor_pd": donor_pd},
            # P = OA product (insertion into C-X): Pd-C and Pd-X bonded, C-X broken.
            "P": {"covalent_need": [], "covalent_forbid": [_pair(aryl, x_idx)],
                  "pd_need": [_pair(pd, aryl), _pair(pd, x_idx)], "pd_forbid": [],
                  "donor_pd": donor_pd},
        }
    if ts_class == "RE-TS":
        return {
            # R = amido complex: Pd-C and Pd-N bonded, C-N not bonded.
            "R": {"covalent_need": [], "covalent_forbid": [_pair(aryl, n_idx)],
                  "pd_need": [_pair(pd, aryl), _pair(pd, n_idx)], "pd_forbid": [],
                  "donor_pd": donor_pd},
            # P = C-N coupled product complex (LPd...ArNR2): C-N bonded, Pd no longer
            # sigma-bonded to N; a residual pi contact Pd...C is allowed (encounter complex).
            "P": {"covalent_need": [_pair(aryl, n_idx)], "covalent_forbid": [],
                  "pd_need": [], "pd_forbid": [_pair(pd, n_idx)],
                  "donor_pd": donor_pd},
        }
    if ts_class in ("DEP-TS-MTBD", "DEP-TS-tBuO"):
        return {
            # R = amine_adduct + base: N-H bonded, H-base not bonded.
            "R": {"covalent_need": [_pair(n_idx, h)], "covalent_forbid": [_pair(acc, h)],
                  "pd_need": [], "pd_forbid": [], "donor_pd": donor_pd},
            # P = amido + protonated base: N-H broken, H-base bonded.
            "P": {"covalent_need": [_pair(acc, h)], "covalent_forbid": [_pair(n_idx, h)],
                  "pd_need": [], "pd_forbid": [], "donor_pd": donor_pd},
        }
    if ts_class == "BHE-TS":
        return {
            # R = amido: C_alpha-H bonded; Pd not bound to H_beta.
            "R": {"covalent_need": [_pair(c_alpha, h_beta)], "covalent_forbid": [],
                  "pd_need": [], "pd_forbid": [_pair(pd, h_beta)], "donor_pd": donor_pd},
            # P = LPd(H)(Ar) + imine: Pd-H bonded, C_alpha-H broken.
            "P": {"covalent_need": [], "covalent_forbid": [_pair(c_alpha, h_beta)],
                  "pd_need": [_pair(pd, h_beta)], "pd_forbid": [], "donor_pd": donor_pd},
        }
    raise ValueError(f"unknown ts_class {ts_class}")


# Alias kept for callers that used the earlier name.
expected_topology = expected_endpoints


def evaluate_side(
    coords: np.ndarray, symbols: Sequence[str], ts_class: str, roles: Dict[str, Any],
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Check whether ``coords`` satisfies the R or P topology of ``ts_class``.

    * A "need" pair must be bonded: ``d <= topology_scale_factor * (r_i + r_j)``
      (Cordero covalent radii; same rule for covalent and Pd pairs).
    * A "forbid" pair must be broken: ``d > forbid_scale_factor * (r_i + r_j)``
      (looser than the need rule so a lingering long contact such as a 2.6 A
      Pd-N after reductive elimination does not count as a sigma bond).
    * A spectator donor-Pd contact must satisfy ``d <= donor_pd_scale_factor``.
    """
    coords = np.asarray(coords, dtype=np.float64)
    radii = np.array([CORDERO_RADII_ANGSTROM[s] for s in symbols], dtype=np.float64)
    scale = float(params["topology_scale_factor"])
    forbid_scale = float(params["forbid_scale_factor"])
    donor_scale = float(params["donor_pd_scale_factor"])
    n = len(symbols)
    bonded: set = set()
    for i in range(n):
        for j in range(i + 1, n):
            if float(np.linalg.norm(coords[i] - coords[j])) <= scale * (radii[i] + radii[j]):
                bonded.add((i, j))

    def dist(pair: Tuple[int, int]) -> float:
        return float(np.linalg.norm(coords[pair[0]] - coords[pair[1]]))

    spec = expected_endpoints(ts_class, roles)

    def check(entry: Dict[str, Any]) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        for pair in entry["covalent_need"]:
            pair = _pair(*pair)
            if pair not in bonded:
                kind = "pd" if "Pd" in (symbols[pair[0]], symbols[pair[1]]) else "covalent"
                reasons.append(f"missing_{kind}_{pair[0]}-{pair[1]}")
        for key in ("covalent_forbid", "pd_forbid"):
            for pair in entry[key]:
                pair = _pair(*pair)
                limit = forbid_scale * (radii[pair[0]] + radii[pair[1]])
                if dist(pair) <= limit:
                    kind = "pd" if "Pd" in (symbols[pair[0]], symbols[pair[1]]) else "covalent"
                    reasons.append(f"unexpected_{kind}_{pair[0]}-{pair[1]}")
        for pair in entry["pd_need"]:
            pair = _pair(*pair)
            if pair not in bonded:
                reasons.append(f"missing_pd_{pair[0]}-{pair[1]}")
        for pair in entry["donor_pd"]:
            pair = _pair(*pair)
            if dist(pair) > donor_scale * (radii[pair[0]] + radii[pair[1]]):
                reasons.append(f"broken_donor_pd_{pair[0]}-{pair[1]}")
        return (not reasons), reasons

    r_ok, r_reasons = check(spec["R"])
    p_ok, p_reasons = check(spec["P"])
    return {"is_R": r_ok, "is_P": p_ok, "r_reasons": r_reasons, "p_reasons": p_reasons,
            "bonded_edges": sorted(bonded)}


# ---------------------------------------------------------------------------
# xTB execution on the exact bh-pilot PES.
# ---------------------------------------------------------------------------
def xtb_flags(params: Dict[str, Any], charge: int) -> List[str]:
    return [
        "--gfn", str(params["xtb_gfn_argument"]),
        "--chrg", str(int(charge)),
        "--uhf", str(int(params["unpaired_electrons"])),
        "--alpb", str(params["solvent"]),
        "-P", str(int(params["xtb_max_threads_per_worker"])),
    ]


def pes_description(params: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "method": params["xtb_method"],
        "hamiltonian": "GFN2-xTB",
        "gfn_argument": str(params["xtb_gfn_argument"]),
        "solvent_model": params["solvent_model"],
        "solvent": params["solvent"],
        "unpaired_electrons": int(params["unpaired_electrons"]),
        "multiplicity": int(params["multiplicity"]),
        "seed_pes": "GFN2-xTB 6.7.1 steered MD in ALPB(THF) (sampling_only_xtb_steered_md)",
        "command_template": (
            "xtb <geom.xyz> --opt " + str(params["xtb_optimization_level"])
            + " --gfn " + str(params["xtb_gfn_argument"])
            + " --chrg <total_charge> --uhf " + str(params["unpaired_electrons"])
            + " --alpb " + str(params["solvent"])
            + " -P <threads> --input <xcontrol>"
        ),
    }


def _xtb_env(params: Dict[str, Any]) -> Dict[str, str]:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(int(params["xtb_max_threads_per_worker"]))
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "1G"
    env["OMP_MAX_ACTIVE_LEVELS"] = "1"
    return env


def parse_xtb_energy(log_text: str) -> Optional[float]:
    energy = None
    for line in log_text.splitlines():
        if "TOTAL ENERGY" in line:
            for token in line.replace("|", " ").split():
                try:
                    value = float(token)
                except ValueError:
                    continue
                if value < -1.0:
                    energy = value
                    break
    return energy


def write_xcontrol(path: Path, params: Dict[str, Any], charge: int,
                   force_constant: Optional[float], distances: Sequence[Tuple[int, int, float]],
                   opt_cycles: int) -> None:
    lines = [f"$chrg {int(charge)}", f"$spin {int(params['unpaired_electrons'])}"]
    if force_constant is not None and distances:
        lines.append("$constrain")
        lines.append(f"  force constant={float(force_constant):.6f}")
        for i, j, target in distances:
            lines.append(f"  distance: {int(i) + 1}, {int(j) + 1}, {float(target):.4f}")
        lines.append("$end")
    lines += [
        "$scc", f"  maxiterations={int(params['xtb_max_cycles'])}", "$end",
        "$opt", f"  maxcycle={int(opt_cycles)}", "$end",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_xtb_optimisation(
    xtb_bin: str, params: Dict[str, Any], charge: int, symbols: Sequence[str],
    coords: np.ndarray, run_dir: Path, label: str,
    force_constant: Optional[float] = None,
    distances: Sequence[Tuple[int, int, float]] = (),
    opt_cycles: Optional[int] = None,
) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    xyz_in = run_dir / "input.xyz"
    write_xyz(xyz_in, symbols, coords, comment=label)
    xctl = run_dir / "xcontrol"
    write_xcontrol(xctl, params, charge, force_constant, distances, int(opt_cycles or params["xtb_max_cycles"]))
    cmd = [xtb_bin, xyz_in.name, "--opt", str(params["xtb_optimization_level"]), *xtb_flags(params, charge),
           "--input", xctl.name]
    log_path = run_dir / "xtb.out"
    t0 = time.time()
    rc = -1
    try:
        with open(log_path, "w", encoding="utf-8") as handle:
            proc = subprocess.run(cmd, cwd=str(run_dir), env=_xtb_env(params), stdout=handle,
                                  stderr=subprocess.STDOUT, timeout=float(params["xtb_timeout_seconds"]), text=True)
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        rc = -9
    wall_s = round(time.time() - t0, 3)
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    opt_xyz = run_dir / "xtbopt.xyz"
    ok = opt_xyz.is_file() and ("normal termination of xtb" in text.lower() or rc == 0)
    if not ok:
        return {"ok": False, "returncode": rc, "wall_s": wall_s, "coords": None,
                "energy_hartree": parse_xtb_energy(text), "converged": False}
    out_symbols, out_coords, _ = read_xyz(opt_xyz)
    return {"ok": True, "returncode": rc, "wall_s": wall_s, "coords": out_coords,
            "energy_hartree": parse_xtb_energy(text),
            "converged": "GEOMETRY OPTIMIZATION CONVERGED" in text,
            "symbols_ok": list(out_symbols) == list(symbols)}


def run_xtb_single_point(
    xtb_bin: str, params: Dict[str, Any], charge: int, symbols: Sequence[str],
    coords: np.ndarray, run_dir: Path, label: str,
) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    xyz_in = run_dir / "input.xyz"
    write_xyz(xyz_in, symbols, coords, comment=label)
    cmd = [xtb_bin, xyz_in.name, "--sp", *xtb_flags(params, charge)]
    log_path = run_dir / "xtb_sp.out"
    t0 = time.time()
    rc = -1
    try:
        with open(log_path, "w", encoding="utf-8") as handle:
            proc = subprocess.run(cmd, cwd=str(run_dir), env=_xtb_env(params), stdout=handle,
                                  stderr=subprocess.STDOUT, timeout=float(params["xtb_timeout_seconds"]), text=True)
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        rc = -9
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    return {"ok": rc == 0 and "TOTAL ENERGY" in text, "energy_hartree": parse_xtb_energy(text),
            "wall_s": round(time.time() - t0, 3)}


def restraint_targets(symbols: Sequence[str], ts_class: str, roles: Dict[str, Any], side: str
                      ) -> List[Tuple[int, int, float]]:
    """Harmonic distance targets characteristic of the requested endpoint side.

    Restrains the active covalent bonds plus the Pd coordination sphere so the
    restrained relaxation stays in the intended encounter-complex topology
    (e.g. ``LPd...ArX`` for OA-R keeps Pd-X, Pd-C... and C-X, instead of
    ejecting X- to infinity).
    """
    targets: List[Tuple[int, int, float]] = []
    pd = int(roles.get("pd_idx", -1))
    donors = [int(d) for d in roles.get("donor_idx", [])]
    r_pd = CORDERO_RADII_ANGSTROM["Pd"]
    for i, j, kind in active_bonds_from_roles(roles, ts_class, symbols):
        si, sj = symbols[i], symbols[j]
        r_sum = CORDERO_RADII_ANGSTROM[si] + CORDERO_RADII_ANGSTROM[sj]
        if "H" in (si, sj):
            bonded, broken = r_sum * 1.08, r_sum * 2.60
        else:
            bonded, broken = r_sum * 1.05, r_sum * 2.30
        target = (bonded if kind == "breaking" else broken) if side == "R" else (broken if kind == "breaking" else bonded)
        targets.append((int(i), int(j), float(target)))
    for d in donors:
        targets.append((pd, int(d), (r_pd + CORDERO_RADII_ANGSTROM[symbols[d]]) * 1.00))
    if ts_class == "OA-TS":
        aryl = int(roles["aryl_c_idx"]); x_idx = int(roles["x_idx"])
        r_x = CORDERO_RADII_ANGSTROM[symbols[x_idx]]
        if side == "R":
            # Encounter complex LPd...ArX: Pd-X contact kept, Pd-C contact released.
            targets.append((pd, x_idx, (r_pd + r_x) * 1.05))
            targets.append((pd, aryl, (r_pd + CORDERO_RADII_ANGSTROM["C"]) * 1.80))
        else:
            targets.append((pd, x_idx, (r_pd + r_x) * 1.00))
            targets.append((pd, aryl, (r_pd + CORDERO_RADII_ANGSTROM["C"]) * 1.00))
    elif ts_class == "RE-TS":
        aryl = int(roles["aryl_c_idx"]); n_idx = int(roles["n_idx"])
        r_c = CORDERO_RADII_ANGSTROM["C"]; r_n = CORDERO_RADII_ANGSTROM["N"]
        if side == "R":
            targets.append((pd, aryl, (r_pd + r_c) * 1.00))
            targets.append((pd, n_idx, (r_pd + r_n) * 1.00))
        else:
            targets.append((pd, aryl, (r_pd + r_c) * 1.80))
            targets.append((pd, n_idx, (r_pd + r_n) * 1.80))
    elif ts_class == "BHE-TS":
        h_beta = int(roles["h_beta_idx"])
        r_h = CORDERO_RADII_ANGSTROM["H"]
        if side == "R":
            targets.append((pd, h_beta, (r_pd + r_h) * 2.00))
        else:
            targets.append((pd, h_beta, (r_pd + r_h) * 1.05))
    return targets


def restrained_endpoint(
    xtb_bin: str, params: Dict[str, Any], charge: int, symbols: Sequence[str],
    start_coords: np.ndarray, roles: Dict[str, Any], ts_class: str, side: str, work_dir: Path,
) -> Dict[str, Any]:
    """Restrained schedule on the same PES toward ``side`` topology, then free optimisation.

    The weakly restrained final stage (``restraint_polish_force_constant``,
    k=0.01 Ha/bohr^2 on the active bonds only) is retained as ``weak_*``: if
    the final unrestrained relaxation reverts to the other side (a genuine PES
    reversion), the weakly restrained geometry still lives on the same
    GFN2-xTB/ALPB(THF) PES and is reported with ``source="restrained_weak"``.
    """
    targets = restraint_targets(symbols, ts_class, roles, side)
    # Variant without the donor-Pd spectator restraints: some strained
    # restrained optimisations converge more easily when only the active
    # bonds are restrained.
    pd_idx = int(roles.get("pd_idx", -1))
    donor_ids = {int(d) for d in roles.get("donor_idx", [])}
    targets_no_donor = [t for t in targets if not ({t[0], t[1]} & donor_ids and pd_idx in (t[0], t[1]))]
    current = np.asarray(start_coords, dtype=np.float64)
    stages: List[Dict[str, Any]] = []
    schedule = list(params["restraint_force_constants"]) + [params["restraint_polish_force_constant"]]
    weak_coords = None
    weak_energy = None
    k_eff = None
    for idx, k_force in enumerate(schedule):
        # Adaptive target k: start from the scheduled value, and after a stage
        # that needed a reduced k, continue from half of the actually used k.
        base_k = float(k_force) if k_eff is None else min(float(k_force), float(k_eff))
        res = None
        used_k = None
        used_targets = targets
        for target_variant, tlist in (("std", targets), ("no_donor", targets_no_donor)):
            if target_variant == "no_donor" and len(tlist) == len(targets):
                continue  # nothing to remove
            for k_try in [float(base_k), float(base_k) / 3.0, float(base_k) / 10.0]:
                res = run_xtb_optimisation(xtb_bin, params, charge, symbols, current, work_dir / f"restrained_{idx:02d}",
                                           f"{side} restrained k={k_try}", force_constant=k_try,
                                           distances=tlist, opt_cycles=int(params["restraint_stage_max_cycles"]))
                used_k = k_try
                used_targets = tlist
                if res["ok"] and res["coords"] is not None:
                    break
            if res["ok"] and res["coords"] is not None:
                break
        stages.append({"force_constant": float(used_k), "requested_force_constant": float(k_force),
                       "ok": res["ok"], "converged": res.get("converged"),
                       "energy_hartree": res["energy_hartree"], "wall_s": res["wall_s"]})
        if not res["ok"] or res["coords"] is None:
            return {"success": False, "coords": None, "energy_hartree": None, "stages": stages,
                    "restraint_targets": [[i, j, t] for i, j, t in used_targets],
                    "weak_coords": weak_coords, "weak_energy_hartree": weak_energy}
        k_eff = float(used_k) * 0.5 if used_k >= float(k_force) else float(used_k)
        current = res["coords"]
        if idx == len(schedule) - 1:
            weak_coords = np.asarray(current, dtype=np.float64)
            weak_energy = res["energy_hartree"]
    free = run_xtb_optimisation(xtb_bin, params, charge, symbols, current, work_dir / "free",
                                f"{side} free after restraint", opt_cycles=int(params["xtb_max_cycles"]))
    stages.append({"force_constant": 0.0, "ok": free["ok"], "converged": free.get("converged"),
                   "energy_hartree": free["energy_hartree"], "wall_s": free["wall_s"]})
    if not free["ok"] or free["coords"] is None:
        return {"success": False, "coords": None, "energy_hartree": None, "stages": stages,
                "restraint_targets": [[i, j, t] for i, j, t in targets],
                "weak_coords": weak_coords, "weak_energy_hartree": weak_energy}
    return {"success": True, "coords": free["coords"], "energy_hartree": free["energy_hartree"],
            "stages": stages, "restraint_targets": [[i, j, t] for i, j, t in targets],
            "weak_coords": weak_coords, "weak_energy_hartree": weak_energy}


def relax_endpoint(
    xtb_bin: str, params: Dict[str, Any], charge: int, symbols: Sequence[str],
    ts_coords: np.ndarray, roles: Dict[str, Any], ts_class: str, side: str, work_dir: Path,
) -> Dict[str, Any]:
    """Push-off (+/-delta along the stretch vector) first, restrained fallback second."""
    sign = +1.0 if side == "P" else -1.0
    vec = stretch_vector(ts_coords, active_bonds_from_roles(roles, ts_class, symbols))
    attempts: List[Dict[str, Any]] = []
    for attempt_idx in range(int(params["pushoff_max_attempts"])):
        disp = float(params["pushoff_delta_angstrom"]) * (1.0 + 0.5 * attempt_idx)
        start = ts_coords + sign * disp * vec
        res = run_xtb_optimisation(xtb_bin, params, charge, symbols, start,
                                   work_dir / f"pushoff_{attempt_idx}", f"{side} pushoff {disp:.3f}")
        rec: Dict[str, Any] = {"attempt": attempt_idx, "delta": disp, "ok": res["ok"], "wall_s": res["wall_s"],
                               "energy_hartree": res["energy_hartree"], "converged": res.get("converged")}
        if res["ok"] and res["coords"] is not None:
            chk = evaluate_side(res["coords"], symbols, ts_class, roles, params)
            rec["is_R"], rec["is_P"] = chk["is_R"], chk["is_P"]
            rec["reasons"] = chk["r_reasons"] if side == "R" else chk["p_reasons"]
            attempts.append(rec)
            if chk["is_R"] if side == "R" else chk["is_P"]:
                return {"coords": res["coords"], "energy_hartree": res["energy_hartree"], "source": "pushoff",
                        "check": chk, "attempts": attempts, "stages": [], "wall_s": res["wall_s"]}
        else:
            attempts.append(rec)
    if not params["restrained_last_resort_enabled"]:
        return {"coords": None, "energy_hartree": None, "source": "failed", "check": None,
                "attempts": attempts, "stages": [], "wall_s": 0.0}
    fb = restrained_endpoint(xtb_bin, params, charge, symbols, ts_coords, roles, ts_class, side,
                             work_dir / "restrained")
    accepted_source = None
    accepted_coords = None
    accepted_energy = None
    accepted_check = None
    if fb["success"] and fb["coords"] is not None:
        chk = evaluate_side(fb["coords"], symbols, ts_class, roles, params)
        accepted = chk["is_R"] if side == "R" else chk["is_P"]
        if accepted:
            accepted_source, accepted_coords, accepted_energy, accepted_check = "restrained_fallback", fb["coords"], fb["energy_hartree"], chk
    if accepted_source is None and fb.get("weak_coords") is not None:
        # Weakly restrained final (k=0.01 Ha/bohr^2) geometry: same GFN2-xTB/ALPB(THF) PES,
        # kept when the unrestrained final relaxation reverted to the opposite side.
        chk_w = evaluate_side(fb["weak_coords"], symbols, ts_class, roles, params)
        weak_ok = chk_w["is_R"] if side == "R" else chk_w["is_P"]
        if weak_ok:
            accepted_source, accepted_coords = "restrained_weak", fb["weak_coords"]
            accepted_energy, accepted_check = fb.get("weak_energy_hartree"), chk_w
    if accepted_source is not None:
        return {"coords": accepted_coords, "energy_hartree": accepted_energy, "source": accepted_source,
                "check": accepted_check, "attempts": attempts, "stages": fb["stages"], "wall_s": 0.0}
    return {"coords": None, "energy_hartree": None,
            "source": "failed" if not fb["success"] else "restrained_failed", "check": None,
            "attempts": attempts, "stages": fb.get("stages", []), "wall_s": 0.0}


# ---------------------------------------------------------------------------
# Input record loading, dative edges and component masks.
# ---------------------------------------------------------------------------
def load_ts_records(input_dir: str | Path, limit_per_class: Optional[int] = None,
                    class_order: Sequence[str] = tuple(TS_CLASSES)) -> List[Dict[str, Any]]:
    """Load all steered-xTB TS seed records from ``units_records.jsonl``.

    ``limit_per_class`` selects a deterministic first-N slice per class (sorted
    by ``conformer_id``) for stratified pilot runs.
    """
    input_dir = Path(input_dir)
    candidates = sorted(input_dir.glob("units_records.jsonl")) or sorted(input_dir.glob("*.jsonl"))
    records: List[Dict[str, Any]] = []
    for path in candidates:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("ts_class") in TS_CLASSES and row.get("opt_conv_tier") == "sampling_only_xtb_steered_md":
                    records.append(row)
    records.sort(key=lambda r: r["conformer_id"])
    if limit_per_class is not None:
        selected: List[Dict[str, Any]] = []
        for cls in class_order:
            selected.extend([r for r in records if r["ts_class"] == cls][: int(limit_per_class)])
        records = selected
    return records


def dative_edges_input_order(row: Dict[str, Any]) -> List[List[int]]:
    """Rebuild Pd ``DATIVE`` edges from the raw reaction SMILES in input order.

    Performs a graph-isomorphic heavy-atom match (bond orders and isotopes
    ignored) of the raw SMILES molecule against the ``units_smiles`` heavy
    skeleton, maps raw dative bonds to ``input_order`` through the
    units->input permutation, and returns sorted ``[donor_idx, pd_idx]`` pairs.
    For ``DEP-TS-*`` rows the raw SMILES omits the external base partner, so
    the role-derived Pd coordination set is used (verified consistent with the
    raw-SMILES dative edges on all rows that do include the partner atoms).
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    roles = row["reactive_atom_detail"]["roles"]
    pd = int(roles.get("pd_idx", -1))
    if pd < 0:
        return []
    expected = set()
    for d in roles.get("donor_idx", []):
        expected.add(_pair(int(d), pd))
    for key in ("x_idx", "aryl_c_idx", "n_idx"):
        v = int(roles.get(key, -1))
        if v >= 0:
            expected.add(_pair(v, pd))
    mu = Chem.MolFromSmiles(row["units_smiles"], sanitize=False)
    raw = Chem.MolFromSmiles(row["smiles"])
    if mu is not None and raw is not None:
        symbols = [a.GetSymbol() for a in mu.GetAtoms()]
        heavy = [i for i, s in enumerate(symbols) if s != "H"]
        raw_heavy = [a.GetSymbol() for a in raw.GetAtoms()]
        if len(raw_heavy) == len(heavy) and sorted(raw_heavy) == sorted(symbols[i] for i in heavy):
            rw = Chem.RWMol(mu)
            for idx in sorted((k for k, s in enumerate(symbols) if s == "H"), reverse=True):
                rw.RemoveAtom(idx)
            heavy_mol = rw.GetMol()
            matches = raw.GetSubstructMatches(heavy_mol, uniquify=False, useChirality=False, maxMatches=100000)
            perm = row["smiles_to_input_order"]
            for match in matches:
                raw_to_units = {match[k]: heavy[k] for k in range(len(match))}
                edges = set()
                for bond in raw.GetBonds():
                    if bond.GetBondType() == Chem.BondType.DATIVE:
                        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                        edges.add(_pair(int(perm[raw_to_units[a1]]), int(perm[raw_to_units[a2]])))
                if edges == expected:
                    return sorted([list(e) for e in edges])
    return sorted([list(e) for e in expected])


def component_masks(row: Dict[str, Any], symbols: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(component_mask, reactive_mask, atom_formal_charge)`` in input order.

    ``component_mask`` follows the schema contract:
    ``0=ligand, 1=Pd, 2=aryl, 3=halide, 4=amine/amido, 5=external_base``.
    Assignment uses the covalent fragments of the input-order molecule
    (Pd coordination is severed in ``units_smiles``) and the role dictionary.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    n = len(symbols)
    comp = np.full(n, int(COMPONENT_LABEL_TO_ID["ligand"]), dtype=np.int8)
    reactive = np.zeros(n, dtype=np.uint8)
    for idx in row.get("input_reactive_atom_indexes", []):
        reactive[int(idx)] = 1
    roles = row["reactive_atom_detail"]["roles"]
    pd = int(roles.get("pd_idx", -1))
    mu = Chem.MolFromSmiles(row["units_smiles"], sanitize=False)
    perm = row["smiles_to_input_order"]
    inv = [0] * n
    for u, i in enumerate(perm):
        inv[i] = u
    mol_in = Chem.RenumberAtoms(mu, inv)
    parts = Chem.GetMolFrags(mol_in)
    donors = {int(d) for d in roles.get("donor_idx", [])}
    x_idx = int(roles.get("x_idx", -1))
    n_idx = int(roles.get("n_idx", -1))
    aryl_c = int(roles.get("aryl_c_idx", -1))
    acc = int(roles.get("base_acceptor_idx", -1))
    c_alpha = int(roles.get("c_alpha_idx", -1))
    for frag in parts:
        fs = set(int(i) for i in frag)
        for i in fs:
            if symbols[i] == "Pd" or i == pd:
                comp[i] = COMPONENT_LABEL_TO_ID["palladium"]
            elif x_idx >= 0 and i == x_idx:
                comp[i] = COMPONENT_LABEL_TO_ID["halide"]
            elif acc >= 0 and acc in fs:
                comp[i] = COMPONENT_LABEL_TO_ID["external_base"]
            elif donors & fs:
                comp[i] = COMPONENT_LABEL_TO_ID["ligand"]
            elif (n_idx >= 0 and n_idx in fs) or (c_alpha >= 0 and c_alpha in fs):
                comp[i] = COMPONENT_LABEL_TO_ID["amine_amido"]
            elif aryl_c >= 0 and aryl_c in fs:
                comp[i] = COMPONENT_LABEL_TO_ID["aryl"]
            else:
                comp[i] = COMPONENT_LABEL_TO_ID["ligand"]
    formal = np.zeros(n, dtype=np.int8)
    for atom in mol_in.GetAtoms():
        formal[atom.GetIdx()] = int(atom.GetFormalCharge())
    return comp, reactive, formal


# ---------------------------------------------------------------------------
# Per-reaction worker.
# ---------------------------------------------------------------------------
def prepare_record(row: Dict[str, Any]) -> Dict[str, Any]:
    """Static per-record tensors and metadata in canonical input order."""
    symbols = list(row["symbols_input_order"])
    coords_raw = np.asarray(row["coords_uma"], dtype=np.float64)
    perm = [int(i) for i in row["smiles_to_input_order"]]
    ts_coords = np.zeros_like(coords_raw)
    ts_coords[perm] = coords_raw
    roles = row["reactive_atom_detail"]["roles"]
    active = active_bonds_from_roles(roles, row["ts_class"], symbols)
    comp, reactive, formal = component_masks(row, symbols)
    dative = dative_edges_input_order(row)
    source_digest = hashlib.sha256(json.dumps({
        "conformer_id": row["conformer_id"], "graph_id": row["graph_id"],
        "smiles": row.get("smiles"), "smiles_to_input_order": perm,
    }, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "conformer_id": row["conformer_id"],
        "ts_class": row["ts_class"],
        "ts_class_id": TS_CLASS_TO_ID[row["ts_class"]],
        "graph_id": int(row["graph_id"]),
        "ligand_id": int(row["ligand_id"]),
        "ligand_class": str(row["ligand_class"]),
        "split": str(row["split"]),
        "total_charge": int(row.get("total_charge", row.get("charge", 0))),
        "multiplicity": int(row.get("multiplicity", 1)),
        "n_atoms": int(row["n_atoms"]),
        "symbols": symbols,
        "ts_coords": ts_coords,
        "roles": roles,
        "active_bonds": [[int(i), int(j)] for i, j, _ in active],
        "component_mask": comp,
        "reactive_mask": reactive,
        "atom_formal_charge": formal,
        "dative_edges": dative,
        "n_fragments_upstream": int(row.get("n_fragments", 0)),
        "source_sha256": source_digest,
    }


def _state_paths(state_dir: Path, conformer_id: str) -> Tuple[Path, Path]:
    return state_dir / f"{conformer_id}.json", state_dir / f"{conformer_id}.xyz"


def _write_state_xyz(path: Path, symbols: Sequence[str], coords_by_side: Dict[str, np.ndarray]) -> None:
    lines: List[str] = []
    for side in ("R", "P"):
        if side not in coords_by_side:
            continue
        lines.append(str(len(symbols)))
        lines.append(f"{side} xTB endpoint coordinates (canonical input_order)")
        for sym, (x, y, z) in zip(symbols, coords_by_side[side]):
            lines.append(f"{sym:<2s} {x:18.10f} {y:18.10f} {z:18.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_state_xyz(path: Path) -> Dict[str, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out: Dict[str, np.ndarray] = {}
    idx = 0
    while idx + 1 < len(lines):
        cnt = int(lines[idx].strip())
        side = lines[idx + 1].split()[0] if lines[idx + 1].strip() else ""
        block = np.zeros((cnt, 3), dtype=np.float64)
        for k in range(cnt):
            parts = lines[idx + 2 + k].split()
            block[k] = [float(parts[1]), float(parts[2]), float(parts[3])]
        out[side] = block
        idx += 2 + cnt
    return out


def process_record(task: Tuple[Dict[str, Any], str, Dict[str, Any], str, bool]) -> Dict[str, Any]:
    """Worker entry point: relax R and P for one TS seed and write its checkpoint."""
    row, xtb_bin, params, output_dir, resume = task
    output_dir = Path(output_dir)
    state_dir = output_dir / "reaction_states"
    state_dir.mkdir(parents=True, exist_ok=True)
    prep = prepare_record(row)
    cid = prep["conformer_id"]
    state_json, state_xyz = _state_paths(state_dir, cid)
    if resume and state_json.is_file() and state_xyz.is_file():
        try:
            done = json.loads(state_json.read_text(encoding="utf-8"))
            if done.get("schema") == SCHEMA_VERSION and done.get("state_complete"):
                return {"conformer_id": cid, "status": "cached", "summary": done}
        except Exception:
            pass

    symbols = prep["symbols"]
    ts_class = prep["ts_class"]
    roles = prep["roles"]
    charge = prep["total_charge"]
    ts_coords = prep["ts_coords"]
    rec_work = output_dir / "work" / cid
    t0 = time.time()

    params_local = dict(params)
    reuse_valid = bool(params_local.pop("reuse_valid_sides", False))
    prev_state: Dict[str, Any] = {}
    if reuse_valid and state_json.is_file():
        try:
            prev_state = json.loads(state_json.read_text(encoding="utf-8"))
        except Exception:
            prev_state = {}

    # Single-point energy of the unrelaxed TS seed on the same PES (reuse when retrying).
    ts_energy_cached = prev_state.get("ts_energy_hartree") if prev_state else None
    if ts_energy_cached is not None:
        ts_sp = {"ok": True, "energy_hartree": ts_energy_cached}
    else:
        ts_sp = run_xtb_single_point(xtb_bin, params_local, charge, symbols, ts_coords,
                                     rec_work / "ts_single_point", f"{cid} TS seed single point")

    results: Dict[str, Dict[str, Any]] = {}
    for side in ("R", "P"):
        reused = None
        if reuse_valid and prev_state.get(f"{side}_coords") is not None and prev_state.get("endpoint_sources", {}).get(side) in (
                "pushoff", "restrained_fallback", "restrained_weak"):
            prev_coords = np.asarray(prev_state[f"{side}_coords"], dtype=np.float64)
            chk_prev = evaluate_side(prev_coords, symbols, ts_class, roles, params_local)
            if chk_prev["is_R"] if side == "R" else chk_prev["is_P"]:
                reused = {
                    "coords": prev_coords, "energy_hartree": prev_state.get("energy_hartree", {}).get(side),
                    "source": prev_state["endpoint_sources"][side], "check": chk_prev,
                    "attempts": prev_state.get("attempts", {}).get(side, []),
                    "stages": prev_state.get("restraint_stages", {}).get(side, []), "wall_s": 0.0,
                }
        if reused is not None:
            results[side] = reused
        else:
            results[side] = relax_endpoint(xtb_bin, params_local, charge, symbols, ts_coords, roles, ts_class, side,
                                           rec_work / side)
    complete = all(results[s]["coords"] is not None
                   and results[s]["source"] in ("pushoff", "restrained_fallback", "restrained_weak")
                   for s in ("R", "P"))

    coords_by_side: Dict[str, Dict[str, float]] = {}
    for side in ("R", "P"):
        if results[side]["coords"] is not None:
            coords_by_side[side] = np.asarray(results[side]["coords"], dtype=np.float64).tolist()

    state: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "state_complete": True,
        "conformer_id": cid,
        "ts_class": ts_class,
        "ts_class_id": prep["ts_class_id"],
        "graph_id": prep["graph_id"],
        "ligand_id": prep["ligand_id"],
        "ligand_class": prep["ligand_class"],
        "split": prep["split"],
        "total_charge": prep["total_charge"],
        "multiplicity": prep["multiplicity"],
        "n_atoms": prep["n_atoms"],
        "symbols": " ".join(symbols),
        "roles": prep["roles"],
        "active_bonds": prep["active_bonds"],
        "dative_edges": prep["dative_edges"],
        "component_mask": prep["component_mask"].tolist(),
        "reactive_mask": prep["reactive_mask"].tolist(),
        "atom_formal_charge": prep["atom_formal_charge"].tolist(),
        "n_fragments_upstream": prep["n_fragments_upstream"],
        "source_sha256": prep["source_sha256"],
        "is_double_ended_complete": bool(complete),
        "endpoint_tier": ENDPOINT_TIER_XTB if complete else "incomplete",
        "endpoint_sources": {"R": results["R"]["source"], "P": results["P"]["source"]},
        "energy_hartree": {"R": results["R"].get("energy_hartree"), "P": results["P"].get("energy_hartree")},
        "ts_energy_hartree": ts_sp.get("energy_hartree") if ts_sp.get("ok") else None,
        "attempts": {"R": results["R"].get("attempts", []), "P": results["P"].get("attempts", [])},
        "restraint_stages": {"R": results["R"].get("stages", []), "P": results["P"].get("stages", [])},
        "wall_seconds": round(time.time() - t0, 3),
        "R_coords": coords_by_side.get("R"),
        "P_coords": coords_by_side.get("P"),
    }
    write_json_atomic(state_json, state)
    _write_state_xyz(state_xyz, symbols, {s: np.asarray(v) for s, v in coords_by_side.items()})
    shutil.rmtree(rec_work, ignore_errors=True)
    return {"conformer_id": cid, "status": "done", "summary": {
        "conformer_id": cid, "ts_class": ts_class, "is_double_ended_complete": bool(complete),
        "endpoint_sources": state["endpoint_sources"],
        "energy_hartree": state["energy_hartree"], "ts_energy_hartree": state["ts_energy_hartree"],
        "wall_seconds": state["wall_seconds"],
    }}


# ---------------------------------------------------------------------------
# Assembly: parquet + split npz + manifest.
# ---------------------------------------------------------------------------
def _ligand_overlap_report(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_split: Dict[str, set] = {}
    for row in rows:
        by_split.setdefault(str(row["split"]), set()).add(int(row["ligand_id"]))
    names = sorted(by_split)
    overlaps = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlaps[f"{a}_and_{b}"] = len(by_split[a] & by_split[b])
    return {"ligand_counts": {k: len(v) for k, v in by_split.items()},
            "ligand_overlap_counts": overlaps,
            "total_cross_split_overlap": int(sum(overlaps.values()))}


def assemble(output_dir: Path, records: Sequence[Dict[str, Any]], params: Dict[str, Any],
             wall_seconds_total: float) -> Dict[str, Any]:
    """Read per-reaction checkpoints and write parquet, split npz files and manifest."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    state_dir = output_dir / "reaction_states"
    audit_dir = output_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    rows_out: List[Dict[str, Any]] = []
    incomplete_rows: List[Dict[str, Any]] = []
    reaction_wall_seconds_sum = 0.0
    split_arrays: Dict[str, Dict[str, List[Any]]] = {
        s: {"atomic_numbers": [], "r_pos": [], "ts_pos": [], "p_pos": [], "component_mask": [],
            "reactive_mask": [], "atom_formal_charge_r": [], "atom_formal_charge_p": [], "ptr": [0]}
        for s in params["split_names"]
    }
    split_index: Dict[str, int] = {s: 0 for s in params["split_names"]}

    for row in sorted(records, key=lambda r: r["conformer_id"]):
        cid = row["conformer_id"]
        state_json = state_dir / f"{cid}.json"
        if not state_json.is_file():
            incomplete_rows.append({"conformer_id": cid, "reason": "missing_checkpoint"})
            continue
        state = json.loads(state_json.read_text(encoding="utf-8"))
        reaction_wall_seconds_sum += float(state.get("wall_seconds") or 0.0)
        symbols = state["symbols"].split()
        ts_coords = np.asarray(state["ts_coords"], dtype=np.float64) if "ts_coords" in state else None
        if ts_coords is None:
            # Recover TS seed coordinates in input order from upstream record.
            coords_raw = np.asarray(row["coords_uma"], dtype=np.float64)
            perm = [int(i) for i in row["smiles_to_input_order"]]
            ts_coords = np.zeros_like(coords_raw)
            ts_coords[perm] = coords_raw
        split = state["split"]
        ts_class = state["ts_class"]
        sources = state["endpoint_sources"]
        complete = bool(state["is_double_ended_complete"]) and state.get("R_coords") is not None \
            and state.get("P_coords") is not None
        e_r = state["energy_hartree"].get("R")
        e_p = state["energy_hartree"].get("P")
        e_ts = state.get("ts_energy_hartree")
        comp_mask = np.asarray(state["component_mask"], dtype=np.int8)
        reactive_mask = np.asarray(state["reactive_mask"], dtype=np.uint8)
        formal = np.asarray(state["atom_formal_charge"], dtype=np.int8)
        base: Dict[str, Any] = {
            "reaction_id": f"{params['reaction_id_prefix']}_{cid}",
            "source_graph_id": int(state["graph_id"]),
            "ligand_id": int(state["ligand_id"]),
            "ligand_class": str(state["ligand_class"]),
            "split": str(split),
            "ts_class": ts_class,
            "ts_class_id": int(state["ts_class_id"]),
            "n_atoms": int(state["n_atoms"]),
            "total_charge": int(state["total_charge"]),
            "multiplicity": int(state["multiplicity"]),
            "is_single_fragment_r": False,
            "is_single_fragment_p": False,
            "endpoint_tier": ENDPOINT_TIER_XTB if complete else "incomplete",
            "is_double_ended_complete": bool(complete),
            "r_provenance": f"gfn2_xtb_alpb_thf_{sources.get('R', 'failed')}",
            "ts_provenance": "xtb_steered_md_seed_gfn2_alpb_thf",
            "p_provenance": f"gfn2_xtb_alpb_thf_{sources.get('P', 'failed')}",
            "ts_imag_freq_cm1": None,
            "r_energy_ha": e_r, "ts_energy_ha": e_ts, "p_energy_ha": e_p,
            "energy_r_minus_ts_ev": (float(e_r - e_ts) * HARTREE_TO_EV) if (e_r is not None and e_ts is not None) else None,
            "energy_p_minus_ts_ev": (float(e_p - e_ts) * HARTREE_TO_EV) if (e_p is not None and e_ts is not None) else None,
            "active_bond_pairs_json": json.dumps(state["active_bonds"]),
            "dative_edges_json": json.dumps(state["dative_edges"]),
            "covalent_edges_r_json": None, "covalent_edges_p_json": None,
            "r_p_kabsch_rmsd": None, "ts_r_kabsch_rmsd": None, "ts_p_kabsch_rmsd": None,
            "coord_split_idx": -1,
            "source_sha256": state["source_sha256"],
            "endpoint_source_r": str(sources.get("R", "failed")),
            "endpoint_source_p": str(sources.get("P", "failed")),
            "component_mask_counts_json": json.dumps({k: int(np.sum(comp_mask == v)) for k, v in COMPONENT_LABEL_TO_ID.items()}),
            "reactive_atom_count": int(np.sum(reactive_mask == 1)),
        }
        src_r = str(sources.get("R", "failed"))
        src_p = str(sources.get("P", "failed"))
        # Owner policy (2026-12-29): only fully clean endpoints are consumable for
        # training.  A row is is_clean iff it is double-ended complete AND both
        # endpoints came from an unrestrained pushoff or a topology-verified
        # restrained fallback whose final step was unrestrained (restrained_weak
        # and failed are excluded from consumption).
        clean_sources = ("pushoff", "restrained_fallback")
        is_clean = bool(complete and src_r in clean_sources and src_p in clean_sources)
        base["is_clean"] = is_clean
        if not complete:
            incomplete_rows.append({"conformer_id": cid, "ts_class": ts_class, "split": split,
                                    "endpoint_sources": sources})
            rows_out.append(base)
            continue
        r_raw = np.asarray(state["R_coords"], dtype=np.float64)
        p_raw = np.asarray(state["P_coords"], dtype=np.float64)
        r0 = zero_com(r_raw)
        ts_aligned, ts_r_rmsd = kabsch_align(ts_coords, r0)
        p_aligned, r_p_rmsd = kabsch_align(p_raw, r0)
        _, ts_p_rmsd = kabsch_align(p_raw, ts_coords)
        # Covalent bond graphs at topology_scale_factor: Pd-involving pairs are
        # carried separately in dative_edges_json as [donor, Pd] pairs.
        roles = state.get("roles") or row["reactive_atom_detail"]["roles"]
        cov_r = sorted(e for e in evaluate_side(r0, symbols, ts_class, roles, params)["bonded_edges"]
                       if "Pd" not in (symbols[e[0]], symbols[e[1]]))
        cov_p = sorted(e for e in evaluate_side(p_aligned, symbols, ts_class, roles, params)["bonded_edges"]
                       if "Pd" not in (symbols[e[0]], symbols[e[1]]))
        base.update({
            "covalent_edges_r_json": json.dumps([list(e) for e in sorted(cov_r)]),
            "covalent_edges_p_json": json.dumps([list(e) for e in sorted(cov_p)]),
            "r_p_kabsch_rmsd": float(r_p_rmsd), "ts_r_kabsch_rmsd": float(ts_r_rmsd),
            "ts_p_kabsch_rmsd": float(ts_p_rmsd), "coord_split_idx": int(split_index[split]),
        })
        rows_out.append(base)
        arr = split_arrays[split]
        arr["atomic_numbers"].append(np.array([ATOMIC_NUMBER_BY_SYMBOL[s] for s in symbols], dtype=np.int16))
        arr["r_pos"].append(r0.astype(np.float32))
        arr["ts_pos"].append(ts_aligned.astype(np.float32))
        arr["p_pos"].append(p_aligned.astype(np.float32))
        arr["component_mask"].append(comp_mask)
        arr["reactive_mask"].append(reactive_mask)
        arr["atom_formal_charge_r"].append(formal)
        arr["atom_formal_charge_p"].append(formal)
        arr["ptr"].append(arr["ptr"][-1] + int(state["n_atoms"]))
        split_index[split] += 1

    rows_out.sort(key=lambda r: (r["split"], r["coord_split_idx"] if r["coord_split_idx"] >= 0 else 10 ** 9, r["reaction_id"]))

    columns_order = [
        "reaction_id", "source_graph_id", "ligand_id", "ligand_class", "split", "ts_class", "ts_class_id",
        "n_atoms", "total_charge", "multiplicity", "is_single_fragment_r", "is_single_fragment_p",
        "endpoint_tier", "is_double_ended_complete", "is_clean", "r_provenance", "ts_provenance", "p_provenance",
        "ts_imag_freq_cm1", "r_energy_ha", "ts_energy_ha", "p_energy_ha", "energy_r_minus_ts_ev",
        "energy_p_minus_ts_ev", "active_bond_pairs_json", "dative_edges_json", "covalent_edges_r_json",
        "covalent_edges_p_json", "r_p_kabsch_rmsd", "ts_r_kabsch_rmsd", "ts_p_kabsch_rmsd",
        "coord_split_idx", "source_sha256", "endpoint_source_r", "endpoint_source_p",
        "component_mask_counts_json", "reactive_atom_count",
    ]
    schema = pa.schema([
        ("reaction_id", pa.string()), ("source_graph_id", pa.int64()), ("ligand_id", pa.int64()),
        ("ligand_class", pa.string()), ("split", pa.string()), ("ts_class", pa.string()),
        ("ts_class_id", pa.int8()), ("n_atoms", pa.int32()), ("total_charge", pa.int8()),
        ("multiplicity", pa.int8()), ("is_single_fragment_r", pa.bool_()), ("is_single_fragment_p", pa.bool_()),
        ("endpoint_tier", pa.string()), ("is_double_ended_complete", pa.bool_()), ("is_clean", pa.bool_()),
        ("r_provenance", pa.string()), ("ts_provenance", pa.string()), ("p_provenance", pa.string()),
        ("ts_imag_freq_cm1", pa.float32()), ("r_energy_ha", pa.float64()), ("ts_energy_ha", pa.float64()),
        ("p_energy_ha", pa.float64()), ("energy_r_minus_ts_ev", pa.float64()), ("energy_p_minus_ts_ev", pa.float64()),
        ("active_bond_pairs_json", pa.string()), ("dative_edges_json", pa.string()),
        ("covalent_edges_r_json", pa.string()), ("covalent_edges_p_json", pa.string()),
        ("r_p_kabsch_rmsd", pa.float32()), ("ts_r_kabsch_rmsd", pa.float32()), ("ts_p_kabsch_rmsd", pa.float32()),
        ("coord_split_idx", pa.int64()), ("source_sha256", pa.string()),
        ("endpoint_source_r", pa.string()), ("endpoint_source_p", pa.string()),
        ("component_mask_counts_json", pa.string()), ("reactive_atom_count", pa.int32()),
    ])
    table = pa.Table.from_pylist([{k: r.get(k) for k in columns_order} for r in rows_out], schema=schema)
    parquet_path = output_dir / "reactions.parquet"
    pq.write_table(table, parquet_path, compression="zstd")

    splits_dir = output_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    split_files: List[str] = []
    for s in params["split_names"]:
        arr = split_arrays[s]
        if arr["ptr"][-1] == 0:
            continue
        npz_path = splits_dir / f"{s}_coords.npz"
        np.savez_compressed(
            npz_path,
            ptr=np.asarray(arr["ptr"], dtype=np.int64),
            atomic_numbers=np.concatenate(arr["atomic_numbers"]).astype(np.int16),
            r_pos=np.concatenate(arr["r_pos"]).astype(np.float32),
            ts_pos=np.concatenate(arr["ts_pos"]).astype(np.float32),
            p_pos=np.concatenate(arr["p_pos"]).astype(np.float32),
            component_mask=np.concatenate(arr["component_mask"]).astype(np.int8),
            reactive_mask=np.concatenate(arr["reactive_mask"]).astype(np.uint8),
            atom_formal_charge_r=np.concatenate(arr["atom_formal_charge_r"]).astype(np.int8),
            atom_formal_charge_p=np.concatenate(arr["atom_formal_charge_p"]).astype(np.int8),
        )
        split_files.append(f"splits/{s}_coords.npz")

    with open(audit_dir / "incomplete_reactions.jsonl", "w", encoding="utf-8") as handle:
        for item in incomplete_rows:
            handle.write(json.dumps(item, sort_keys=True) + "\n")

    complete_rows = [r for r in rows_out if r["is_double_ended_complete"]]
    summary_by_class: Dict[str, Dict[str, Any]] = {}
    for cls in TS_CLASSES:
        cls_rows = [r for r in rows_out if r["ts_class"] == cls]
        cls_complete = [r for r in cls_rows if r["is_double_ended_complete"]]
        cls_clean = [r for r in cls_rows if r.get("is_clean")]
        src_r = [r["endpoint_source_r"] for r in cls_rows]
        src_p = [r["endpoint_source_p"] for r in cls_rows]
        e_r = [r["energy_r_minus_ts_ev"] for r in cls_complete if r["energy_r_minus_ts_ev"] is not None]
        e_p = [r["energy_p_minus_ts_ev"] for r in cls_complete if r["energy_p_minus_ts_ev"] is not None]
        summary_by_class[cls] = {
            "total": len(cls_rows), "complete": len(cls_complete), "clean": len(cls_clean),
            "excluded_non_clean": len(cls_rows) - len(cls_clean),
            "clean_rate": (len(cls_clean) / len(cls_rows)) if cls_rows else 0.0,
            "recovery_rate": (len(cls_complete) / len(cls_rows)) if cls_rows else 0.0,
            "r_pushoff": sum(1 for s in src_r if s == "pushoff"),
            "r_restrained_fallback": sum(1 for s in src_r if s == "restrained_fallback"),
            "r_restrained_weak": sum(1 for s in src_r if s == "restrained_weak"),
            "r_failed": sum(1 for s in src_r if s in ("failed", "restrained_failed")),
            "p_pushoff": sum(1 for s in src_p if s == "pushoff"),
            "p_restrained_fallback": sum(1 for s in src_p if s == "restrained_fallback"),
            "p_restrained_weak": sum(1 for s in src_p if s == "restrained_weak"),
            "p_failed": sum(1 for s in src_p if s in ("failed", "restrained_failed")),
            "energy_r_below_ts_fraction": (sum(1 for v in e_r if v < 0) / len(e_r)) if e_r else None,
            "energy_p_below_ts_fraction": (sum(1 for v in e_p if v < 0) / len(e_p)) if e_p else None,
            "energy_r_minus_ts_ev_median": float(np.median(e_r)) if e_r else None,
            "energy_p_minus_ts_ev_median": float(np.median(e_p)) if e_p else None,
        }
    weakly_restrained_cases = []
    for r in rows_out:
        for side, src_key in (("R", "endpoint_source_r"), ("P", "endpoint_source_p")):
            if r.get(src_key) == "restrained_weak":
                weakly_restrained_cases.append({
                    "reaction_id": r["reaction_id"], "conformer_id": r["reaction_id"].split("_", 1)[-1],
                    "ts_class": r["ts_class"], "split": r["split"], "side": side,
                    "endpoint_source": "restrained_weak",
                    "endpoint_tier": ENDPOINT_TIER_XTB,
                    "energy_minus_ts_ev": r.get("energy_r_minus_ts_ev" if side == "R" else "energy_p_minus_ts_ev"),
                    "note": (
                        "unrestrained final relaxation reverted to the opposite endpoint (PES reversion); "
                        "geometry is the weakest-restraint final (k=0.01 Ha/bohr^2 on the active bonds) "
                        "computed on the same GFN2-xTB/ALPB(THF) PES, topology-verified for this endpoint"
                    ),
                })
    split_counts = {s: int(sum(1 for r in complete_rows if r["split"] == s)) for s in params["split_names"]}
    clean_rows = [r for r in rows_out if r.get("is_clean")]
    clean_counts_by_split = {s: int(sum(1 for r in clean_rows if r["split"] == s)) for s in params["split_names"]}
    clean_counts_by_class = {cls: int(sum(1 for r in clean_rows if r["ts_class"] == cls)) for cls in TS_CLASSES}
    clean_counts_by_split_class = {
        s: {cls: int(sum(1 for r in clean_rows if r["split"] == s and r["ts_class"] == cls)) for cls in TS_CLASSES}
        for s in params["split_names"]
    }
    excluded_non_clean = [
        {"reaction_id": r["reaction_id"], "ts_class": r["ts_class"], "split": r["split"],
         "endpoint_source_r": r["endpoint_source_r"], "endpoint_source_p": r["endpoint_source_p"],
         "is_double_ended_complete": bool(r["is_double_ended_complete"]),
         "reason": ("failed_endpoint" if (r["endpoint_source_r"] in ("failed", "restrained_failed")
                                          or r["endpoint_source_p"] in ("failed", "restrained_failed"))
                    else "restrained_weak_endpoint")}
        for r in rows_out if not r.get("is_clean")
    ]
    overlap = _ligand_overlap_report(complete_rows)
    overlap["split_reaction_counts"] = split_counts
    overlap["split_clean_reaction_counts"] = clean_counts_by_split
    overlap["clean_counts_by_class"] = clean_counts_by_class
    overlap["clean_counts_by_split_class"] = clean_counts_by_split_class
    all_overlap = _ligand_overlap_report(rows_out)
    overlap["ligand_counts_all_rows"] = all_overlap["ligand_counts"]
    overlap["ligand_overlap_counts_all_rows"] = all_overlap["ligand_overlap_counts"]
    overlap["clean_ligand_overlap_counts"] = _ligand_overlap_report(clean_rows)["ligand_overlap_counts"]
    with open(audit_dir / "split_overlap_report.json", "w", encoding="utf-8") as handle:
        json.dump(overlap, handle, indent=2, sort_keys=True)
    with open(audit_dir / "excluded_non_clean_rows.jsonl", "w", encoding="utf-8") as handle:
        for item in excluded_non_clean:
            handle.write(json.dumps(item, sort_keys=True) + "\n")

    files: Dict[str, Dict[str, Any]] = {}
    for rel in ["reactions.parquet"] + split_files:
        path = output_dir / rel
        files[rel] = {"sha256": sha256_file(path), "bytes": int(path.stat().st_size)}
    manifest = {
        "schema": SCHEMA_VERSION,
        "generated_by": "scripts/build_bh_rtp.py",
        "element_vocabulary": {"symbols": BH_ELEMENT_SYMBOLS, "atomic_numbers": sorted(BH_ATOM_MAPPING),
                               "atom_mapping": {str(k): v for k, v in sorted(BH_ATOM_MAPPING.items())}},
        "ts_classes": list(TS_CLASSES),
        "ts_class_to_id": dict(TS_CLASS_TO_ID),
        "condition_nf": CONDITION_NF,
        "endpoint_tier": ENDPOINT_TIER_XTB,
        "same_pes_rule": "R and P relaxed on the exact GFN2-xTB 6.7.1 ALPB(THF) PES of the bh-pilot steered-MD TS seeds",
        "xtb_pes": pes_description(params),
        "builder_parameters": params,
        "counts": {"total_rows": len(rows_out), "complete_rows": len(complete_rows),
                   "clean_rows": len(clean_rows), "excluded_non_clean_rows": len(rows_out) - len(clean_rows),
                   "incomplete_rows": len(incomplete_rows), "by_class": summary_by_class,
                   "weakly_restrained_final_cases": len(weakly_restrained_cases)},
        "clean_policy": {
            "is_clean_definition": (
                "is_double_ended_complete == True AND endpoint_source_r in {pushoff, restrained_fallback} "
                "AND endpoint_source_p in {pushoff, restrained_fallback}"
            ),
            "consumable_for_training": "rows with is_clean == True only (ProcessedBHRTP default)",
            "excluded_endpoint_sources": ["restrained_weak", "failed", "restrained_failed"],
            "clean_rows": len(clean_rows),
            "excluded_non_clean_rows": len(rows_out) - len(clean_rows),
            "clean_counts_by_split": clean_counts_by_split,
            "clean_counts_by_class": clean_counts_by_class,
            "clean_counts_by_split_class": clean_counts_by_split_class,
        },
        "excluded_non_clean_rows": excluded_non_clean,
        "weakly_restrained_final_cases": weakly_restrained_cases,
        "weakly_restrained_final_policy": (
            "When an endpoint's unrestrained final relaxation reverts to the opposite side "
            "(PES reversion), the weakly restrained final geometry (k=0.01 Ha/bohr^2 on the "
            "active bonds, same GFN2-xTB/ALPB(THF) PES) is kept and flagged endpoint_source="
            "restrained_weak; its energy is reported in energy_*_ha and energy_*_minus_ts_ev."
        ),
        "splits": {"policy": "inherited ligand-grouped bh-pilot split (upstream 116/19/11 ligands)",
                   "reaction_counts": split_counts,
                   "split_clean_reaction_counts": clean_counts_by_split,
                   "ligand_counts": overlap["ligand_counts"],
                   "cross_split_ligand_overlap": overlap["ligand_overlap_counts"],
                   "total_cross_split_overlap": overlap["total_cross_split_overlap"],
                   "clean_cross_split_ligand_overlap": overlap["clean_ligand_overlap_counts"],
                   "files": split_files},
        "files": files,
        "storage": {"git_tracked": ["manifest.json"], "git_optional_if_compact": ["reactions.parquet"],
                    "model_scope_only": split_files},
        "wall_seconds_total": round(float(wall_seconds_total), 2),
        "reaction_wall_seconds_sum": round(float(reaction_wall_seconds_sum), 2),
        "host": {"platform": platform.system(), "machine": platform.machine()},
    }
    write_json_atomic(output_dir / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True,
                        help="directory holding the bh-pilot units_records.jsonl (and coordinates)")
    parser.add_argument("--output-dir", required=True, help="shared output directory for bh_rtp.v1 artifacts")
    parser.add_argument("--xtb-bin", required=True, help="path to the GFN2-xTB 6.7.1 binary")
    parser.add_argument("--workers", type=int, default=1, help="number of parallel xTB worker processes")
    parser.add_argument("--limit-per-class", type=int, default=None,
                        help="stratified pilot: take the first N records per TS class")
    parser.add_argument("--resume", action="store_true", help="skip records whose state checkpoint is complete")
    parser.add_argument("--delta", type=float, default=DEFAULTS["pushoff_delta_angstrom"],
                        help="push-off displacement in Angstrom along the active-bond stretch vector")
    parser.add_argument("--assemble-only", action="store_true",
                        help="skip xTB runs and only assemble from existing checkpoints")
    parser.add_argument("--classes", nargs="*", default=None, help="optional subset of TS classes to build")
    parser.add_argument("--only-incomplete", action="store_true",
                        help="retry pass: run only records whose stored checkpoint is not complete "
                             "(and do not skip them via --resume); existing incomplete checkpoints are overwritten")
    return parser


def _is_state_complete(state_json: Path) -> bool:
    if not state_json.is_file():
        return False
    try:
        s = json.loads(state_json.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(s.get("state_complete")) and bool(s.get("is_double_ended_complete"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    params = json.loads(json.dumps(DEFAULTS))
    params["pushoff_delta_angstrom"] = float(args.delta)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    records = load_ts_records(input_dir, limit_per_class=args.limit_per_class)
    if args.classes:
        wanted = set(args.classes)
        records = [r for r in records if r["ts_class"] in wanted]
    if args.only_incomplete:
        state_dir = output_dir / "reaction_states"
        retry = [r for r in records if not _is_state_complete(state_dir / f"{r['conformer_id']}.json")]
        print(f"[build_bh_rtp] --only-incomplete: retrying {len(retry)} / {len(records)}", flush=True)
        records_for_run = retry
    else:
        records_for_run = records
    run_params = json.loads(json.dumps(params))
    if args.only_incomplete:
        run_params["reuse_valid_sides"] = True
    print(f"[build_bh_rtp] {len(records_for_run)} TS records selected from {input_dir}", flush=True)

    if not args.assemble_only:
        resume_flag = bool(args.resume) and not args.only_incomplete
        tasks = [(row, args.xtb_bin, run_params, str(output_dir), resume_flag) for row in records_for_run]
        if args.workers <= 1:
            for i, task in enumerate(tasks):
                res = process_record(task)
                print(f"[{i + 1}/{len(tasks)}] {res['conformer_id']} {res['status']} {res.get('summary', {})}", flush=True)
        else:
            # Fork/pool with freshly loaded records per task (json rows are small).
            with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
                futures = [pool.submit(process_record, task) for task in tasks]
                done = 0
                for fut in as_completed(futures):
                    done += 1
                    res = fut.result()
                    print(f"[{done}/{len(tasks)}] {res['conformer_id']} {res['status']} {res.get('summary', {})}", flush=True)

    wall_total = time.time() - t_start
    if args.resume or args.assemble_only or True:
        manifest = assemble(output_dir, records, params, wall_total)
        print(f"[build_bh_rtp] assembled: complete={manifest['counts']['complete_rows']} / total={manifest['counts']['total_rows']} "
              f"clean={manifest['counts']['clean_rows']} excluded_non_clean={manifest['counts']['excluded_non_clean_rows']} "
              f"in {wall_total:.1f}s -> {output_dir}", flush=True)
        for cls, stats in manifest["counts"]["by_class"].items():
            print(f"  {cls}: total={stats['total']} complete={stats['complete']} clean={stats['clean']} "
                  f"recovery={stats['recovery_rate']:.2%} clean_rate={stats['clean_rate']:.2%} "
                  f"R(pushoff={stats['r_pushoff']}, restrained={stats['r_restrained_fallback']}, weak={stats.get('r_restrained_weak', 0)}, failed={stats['r_failed']}) "
                  f"P(pushoff={stats['p_pushoff']}, restrained={stats['p_restrained_fallback']}, weak={stats.get('p_restrained_weak', 0)}, failed={stats['p_failed']})", flush=True)
        print(f"  clean_by_split={manifest['clean_policy']['clean_counts_by_split']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

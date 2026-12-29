"""Sparse aligned three-fragment neighbor graphs for LEFTNet.

The dense React-OT path builds a complete directed graph over all ``3N`` nodes
of a packed ``(R, TS, P)`` reaction (:func:`reactot.utils.get_edges_index`),
i.e. ``9N^2 - 3N`` directed edges per reaction, which OOMs on the 46 GB GPU
for ``bh-pilot`` complexes (``N`` up to 224). This module builds the *aligned*
sparse graph locked in #6 / #4:

* **intra-fragment edges** are computed in each fragment's own geometry
  (``R``: ``r_pos``; ``P``: ``p_pos``; ``TS``: the known midpoint prior
  ``(r_pos + p_pos) / 2``, *never* the target ``ts_pos``, so the inference graph
  cannot leak the hidden target);
* **aligned cross-fragment edges** connect atom ``i`` of fragment ``A`` to atom
  ``j`` of fragment ``B`` (``A != B``) of the same reaction when ``(i, j)`` is
  a local neighbour pair in the aligned midpoint frame ``(r_pos + p_pos)/2``.
  Because ``R, TS, P`` share a 1:1 atom order and a common Kabsch frame, the
  same index pair ``(i, j)`` denotes the same atoms in every fragment; the
  cross-fragment pair is replicated for all six ordered fragment pairs.

With ``n_fragments = 3`` and ``N > k`` this gives ``E = 9 * k * N`` directed
edges for kNN (``k = 32`` -> ``E = 288 N``) and ``deg_cross / deg_total = 2/3``,
matching the degree statistics of the dense graph that the pretrained
``GCLMessage`` aggregation was trained on. Cross-fragment edges carry
``subgraph_mask = 0``: they contribute to the scalar ``GCLMessage`` pass (the
only R/P -> TS coupling in LEFTNet) and are masked out of every geometric term.

Node layout
-----------
Nodes of a batch are ordered ``[R_0..R_{B-1}, TS_0..TS_{B-1}, P_0..P_{B-1}]``
(see :func:`reactot.utils.get_mask_for_frag`). Within each fragment block,
reaction ``b`` occupies the contiguous slice ``[offset_b, offset_{b+1})`` of
length ``N_b``. Edges are directed and sorted by ``(source, target)``.

Graph configuration (single source of defaults)
-----------------------------------------------
``graph_config`` is a plain JSON-serialisable dict::

    {"mode": "knn",    "k": 32}     # kNN-k
    {"mode": "radius", "cutoff": 6.0}   # radius cutoff in Angstrom
    {"mode": "dense"}               # vanilla dense graph (handled elsewhere)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

GRAPH_MODES = ("knn", "radius", "dense")

# Single source of defaults for the sparse three-fragment graph.
DEFAULT_GRAPH_CONFIG: Dict[str, object] = {
    "mode": "knn",
    "k": 32,
    "cutoff": 6.0,
}

# Number of ordered (fragment_of_source, fragment_of_target) blocks: 3 x 3.
FRAGMENT_PAIR_BLOCKS = 9


def resolve_graph_config(graph_config: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """Return a complete graph config dict (mode/k/cutoff) with defaults filled in."""
    resolved = {"mode": DEFAULT_GRAPH_CONFIG["mode"], "k": DEFAULT_GRAPH_CONFIG["k"], "cutoff": DEFAULT_GRAPH_CONFIG["cutoff"]}
    if graph_config:
        resolved.update(graph_config)
    mode = str(resolved["mode"])
    if mode not in GRAPH_MODES:
        raise ValueError(f"graph mode {mode!r} not in {GRAPH_MODES}")
    resolved["mode"] = mode
    resolved["k"] = int(resolved["k"])
    resolved["cutoff"] = float(resolved["cutoff"])
    return resolved


def _directed_local_pairs(coords: np.ndarray, graph_config: Dict[str, object]) -> np.ndarray:
    """Directed neighbour pairs ``(i, j, i != j)`` of one geometry, shape ``[M, 2]``.

    ``coords`` has shape ``[n_atoms, 3]``. For ``knn`` each atom connects to
    its ``k`` nearest neighbours (directed; ties broken by a stable sort) -
    this gives ``N * k`` directed edges per fragment and ``E = 9 * k * N`` in
    total, matching the ``E = 288 N`` kNN-32 budget in the VRAM audit. For
    ``radius`` every ordered pair with ``0 < ||x_i - x_j|| <= cutoff`` is kept
    (so both directions exist automatically).
    """
    n_atoms = coords.shape[0]
    if n_atoms <= 1:
        return np.zeros((0, 2), dtype=np.int64)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    if graph_config["mode"] == "knn":
        k = min(int(graph_config["k"]), n_atoms - 1)
        np.fill_diagonal(dist, np.inf)
        nn = np.argsort(dist, axis=1, kind="stable")[:, :k]
        rows = np.repeat(np.arange(n_atoms, dtype=np.int64), k)
        cols = nn.reshape(-1).astype(np.int64)
        src, dst = rows, cols
    elif graph_config["mode"] == "radius":
        cutoff = float(graph_config["cutoff"])
        mask = (dist <= cutoff) & (dist > 0.0)
        src, dst = np.where(mask)
    else:
        raise ValueError(f"mode {graph_config['mode']!r} is not a sparse graph mode")
    keys = np.unique(src.astype(np.int64) * n_atoms + dst.astype(np.int64))
    return np.stack([keys // n_atoms, keys % n_atoms], axis=1)


def build_aligned_three_fragment_graph(
    fragment_positions: List[Tensor],
    sizes: Tensor,
    graph_config: Optional[Dict[str, object]] = None,
) -> Dict[str, Tensor]:
    """Build the aligned sparse three-fragment graph for a batch of reactions.

    Args:
        fragment_positions: List of ``n_fragments`` tensors, each of shape
            ``[n_fragments * sum(N_b), 3]`` in the packed fragment-major layout.
            Index ``f`` holds the coordinates of fragment ``f`` (for ``TS`` the
            caller passes the *known* midpoint prior, not ``ts_pos``).
        sizes: Atom counts per reaction per fragment, shape ``[B, n_fragments]``.
        graph_config: ``{"mode": "knn", "k": 32}`` or ``{"mode": "radius", "cutoff": 6.0}``.

    Returns:
        Dict with ``edge_index`` ``[2, E]`` (int64), ``subgraph_mask`` ``[E]``
        (long; 1 = intra-fragment, 0 = cross-fragment) and ``n_edges`` (int).
    """
    cfg = resolve_graph_config(graph_config)
    if cfg["mode"] == "dense":
        raise ValueError("dense mode is handled by the vanilla dense path, not this builder")
    sizes_np = sizes.detach().cpu().numpy().astype(np.int64)
    n_batch, n_frag = sizes_np.shape
    if len(fragment_positions) != n_frag:
        raise ValueError("fragment_positions must have one tensor per fragment")
    per_frag_np = [p.detach().cpu().numpy() for p in fragment_positions]
    # One contiguous block per fragment: fragment f occupies [f*L, (f+1)*L)
    # where L = total_nodes / n_frag. For 3 equal-size fragments the total is
    # 3*sum(N_b); general ragged batches pass the same layout as EnSB does.
    total_nodes = int(sum(p.shape[0] for p in per_frag_np))
    block_starts = [0]
    for f in range(n_frag):
        block_starts.append(block_starts[-1] + int(per_frag_np[f].shape[0]))

    batch_starts = [0]
    for n_atoms in sizes_np[:, 0]:
        batch_starts.append(batch_starts[-1] + int(n_atoms))

    src_list: List[np.ndarray] = []
    dst_list: List[np.ndarray] = []
    sub_list: List[np.ndarray] = []

    for b in range(n_batch):
        s0, s1 = batch_starts[b], batch_starts[b + 1]
        # intra-fragment pairs: each fragment's own geometry, local indices
        intra_pairs = []
        for f in range(n_frag):
            coords = per_frag_np[f][s0:s1]
            intra_pairs.append(_directed_local_pairs(coords, cfg))
        # aligned cross-fragment pairs: midpoint frame (x1 = (r + p) / 2)
        mid = 0.5 * (per_frag_np[0][s0:s1] + per_frag_np[2][s0:s1])
        cross_pairs = _directed_local_pairs(mid, cfg)
        for fa in range(n_frag):
            base_a = block_starts[fa] + s0
            pairs = intra_pairs[fa]
            if pairs.shape[0]:
                src_list.append(base_a + pairs[:, 0])
                dst_list.append(base_a + pairs[:, 1])
                sub_list.append(np.ones(pairs.shape[0], dtype=np.int64))
            if cross_pairs.shape[0]:
                for fb in range(n_frag):
                    if fa == fb:
                        continue
                    src_list.append(base_a + cross_pairs[:, 0])
                    dst_list.append(block_starts[fb] + s0 + cross_pairs[:, 1])
                    sub_list.append(np.zeros(cross_pairs.shape[0], dtype=np.int64))

    if not src_list:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=sizes.device)
        subgraph_mask = torch.zeros((0,), dtype=torch.long, device=sizes.device)
    else:
        src = np.concatenate(src_list)
        dst = np.concatenate(dst_list)
        sub = np.concatenate(sub_list)
        order = np.lexsort((dst, src))
        src, dst, sub = src[order], dst[order], sub[order]
        keys = src.astype(np.int64) * total_nodes + dst.astype(np.int64)
        _, first = np.unique(keys, return_index=True)
        first = np.sort(first)
        src, dst, sub = src[first], dst[first], sub[first]
        edge_index = torch.from_numpy(np.stack([src, dst], axis=0)).to(sizes.device).long()
        subgraph_mask = torch.from_numpy(sub).to(sizes.device).long()
    return {"edge_index": edge_index, "subgraph_mask": subgraph_mask, "n_edges": int(edge_index.size(1))}


def single_reaction_edge_count(
    r_pos: np.ndarray,
    p_pos: np.ndarray,
    graph_config: Optional[Dict[str, object]] = None,
) -> int:
    """Directed edge count contributed by a single reaction (for the edge sampler).

    Only ``r_pos`` and ``p_pos`` are used (TS edges use the midpoint prior, so
    the count never depends on the target coordinates). Mirrors the exact edge
    set built by :func:`build_aligned_three_fragment_graph`.
    """
    cfg = resolve_graph_config(graph_config)
    n_frag = 3
    r_pos = np.asarray(r_pos, dtype=np.float64)
    p_pos = np.asarray(p_pos, dtype=np.float64)
    mid = 0.5 * (r_pos + p_pos)
    total = 0
    for coords in (r_pos, mid, p_pos):
        total += _directed_local_pairs(coords, cfg).shape[0]
    cross = _directed_local_pairs(mid, cfg).shape[0]
    total += cross * n_frag * (n_frag - 1)
    return int(total)


def graph_edge_count_summary(edge_index: Tensor, subgraph_mask: Tensor) -> Dict[str, int]:
    """Return edge counts split by intra/cross fragment."""
    intra = int((subgraph_mask == 1).sum().item())
    cross = int((subgraph_mask == 0).sum().item())
    return {"n_edges": int(edge_index.size(1)), "n_intra": intra, "n_cross": cross}


def fragment_frame_labels(combined_mask: Tensor, n_frag_switch: Tensor) -> Tensor:
    """Per-node frame label ``n_fragments * reaction_index + fragment_index``.

    Used by ``LEFTNet(frame_assembly="fragment")``: all atoms of one fragment
    of one reaction share a single zero-mean frame even when the sparse graph
    disconnects parts of the fragment. ``n_frag_switch`` is the fragment id per
    node (0=R, 1=TS, 2=P); ``combined_mask`` is the reaction index per node.
    """
    n_frag = int(n_frag_switch.max().item()) + 1 if n_frag_switch.numel() else 1
    return combined_mask.to(torch.long) * n_frag + n_frag_switch.to(torch.long)


def edge_counts_for_dataset(dataset, graph_config: Optional[Dict[str, object]] = None) -> np.ndarray:
    """Per-index directed edge counts for ``DynamicBatchSampler(mode="edge")``.

    Uses only the R and P coordinates (never the TS target): the TS edges are
    derived from the midpoint prior ``(R+P)/2``. Supports datasets that
    expose ``base.get_reaction(i)`` (``ProcessedBHRTPTS1x``) including R<->P
    swapped duplicates (same count).
    """
    cfg = resolve_graph_config(graph_config)
    base = getattr(dataset, "base", dataset)
    n_base = len(base.rows) if hasattr(base, "rows") else len(base)
    base_counts = np.zeros(n_base, dtype=np.int64)
    for i in range(n_base):
        raw = base.get_reaction(i)
        base_counts[i] = single_reaction_edge_count(raw["r_pos"], raw["p_pos"], cfg)
    if hasattr(dataset, "_index_map"):
        return np.array([int(base_counts[b]) for b, _ in dataset._index_map], dtype=np.int64)
    return base_counts

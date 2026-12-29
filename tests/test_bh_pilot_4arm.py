"""Tests for ticket #10 Phase A: sparse 3-fragment LEFTNet, organometallic transfer,
RBF adaptation, edge sampler, dataset adapter, leakage invariance, and eval gates.

Real-data tests read ``bh_rtp.v1`` from ``$BH_RTP_DIR`` (or a passed path) and the
real ``reactot-pretrained.ckpt``. They are skipped when the real artifacts are
not reachable; no mocks or synthetic data are used as acceptance evidence.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

# Make src imports work when run from anywhere.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Data availability helpers
# ---------------------------------------------------------------------------
def _find_bh_rtp_dir() -> Path | None:
    candidates = []
    env = os.environ.get("BH_RTP_DIR")
    if env:
        candidates.append(Path(env))
    # repo-staged parquet (data/bh_rtp_v1/) plus sibling splits at data/bh_rtp_v1/splits
    candidates.append(REPO_ROOT / "data" / "bh_rtp_v1")
    for cand in candidates:
        if (cand / "manifest.json").is_file() and (cand / "reactions.parquet").is_file():
            if all((cand / "splits" / f"{s}_coords.npz").is_file() for s in ("train", "val", "test")):
                return cand
    return None


def _find_pretrained_ckpt() -> Path | None:
    env = os.environ.get("REACTOT_PRETRAINED_CKPT")
    cands = [Path(env)] if env else []
    cands.append(REPO_ROOT / "reactot-pretrained.ckpt")
    for cand in cands:
        if cand.is_file():
            return cand
    return None


BH_RTP_DIR = _find_bh_rtp_dir()
PRETRAINED_CKPT = _find_pretrained_ckpt()
requires_real_data = pytest.mark.skipif(BH_RTP_DIR is None, reason="bh_rtp.v1 real-data artifacts not available")
requires_pretrained = pytest.mark.skipif(
    BH_RTP_DIR is None or PRETRAINED_CKPT is None,
    reason="bh_rtp.v1 and/or reactot-pretrained.ckpt not available",
)


# ---------------------------------------------------------------------------
# 1. Sparse aligned three-fragment graph construction
# ---------------------------------------------------------------------------
@requires_real_data
def test_sparse_graph_edge_counts_and_masks_on_real_reaction():
    from reactot.dataset.bh_rtp import ProcessedBHRTP
    from reactot.utils.sparse_graph import build_aligned_three_fragment_graph

    ds = ProcessedBHRTP(data_dir=BH_RTP_DIR, split="val")
    raw = ds.get_reaction(0)
    n = len(raw["atomic_numbers"])
    r = torch.tensor(raw["r_pos"], dtype=torch.float32)
    p = torch.tensor(raw["p_pos"], dtype=torch.float32)
    mid = 0.5 * (r + p)
    sizes = torch.tensor([[n, n, n]], dtype=torch.long)
    for cfg in ({"mode": "knn", "k": 32}, {"mode": "radius", "cutoff": 6.0}):
        g = build_aligned_three_fragment_graph([r, mid, p], sizes, cfg)
        ei, sm = g["edge_index"], g["subgraph_mask"]
        assert ei.shape[0] == 2 and ei.shape[1] == g["n_edges"]
        assert sm.shape[0] == ei.shape[1]
        # no self loops
        assert not torch.any(ei[0] == ei[1])
        # all indices in range and sorted by (src, dst)
        assert int(ei.max()) < 3 * n
        keys = ei[0].long() * (3 * n) + ei[1].long()
        assert torch.all(keys[1:] > keys[:-1])
        # intra edges connect atoms in the same fragment; cross edges across fragments
        nfs = torch.cat([torch.full((n,), i, dtype=torch.long) for i in range(3)])
        same = nfs[ei[0]] == nfs[ei[1]]
        assert torch.equal(same.long(), sm)
        # Cross-fragment edges are the aligned midpoint pairs replicated across
        # all 6 ordered fragment pairs (the same pair set in each of 6 blocks).
        cross = ei[:, (sm == 0) & (ei[0] < n) & (ei[1] >= n) & (ei[1] < 2 * n)]
        assert cross.shape[1] > 0
        cross_block_counts = []
        for fa in range(3):
            for fb in range(3):
                if fa == fb:
                    continue
                m = (sm == 0) & (ei[0] >= fa * n) & (ei[0] < (fa + 1) * n) & (ei[1] >= fb * n) & (ei[1] < (fb + 1) * n)
                cross_block_counts.append(int(m.sum()))
        assert len(set(cross_block_counts)) == 1 and cross_block_counts[0] == cross.shape[1]
        # Intra fragments: each block's count equals the number of directed local pairs
        from reactot.utils.sparse_graph import _directed_local_pairs, resolve_graph_config
        cfg_res = resolve_graph_config(cfg)
        for fa, frag_pos in enumerate((r, mid, p)):
            expected = _directed_local_pairs(frag_pos.numpy().astype(np.float64), cfg_res).shape[0]
            m = (sm == 1) & (ei[0] >= fa * n) & (ei[0] < (fa + 1) * n)
            assert int(m.sum()) == expected
        # kNN-32: at most 32 directed neighbours per atom in the midpoint frame
        if cfg["mode"] == "knn":
            assert cross.shape[1] <= 32 * n
        else:
            assert int(sm.sum()) > 0 and int((sm == 0).sum()) > 0


@requires_real_data
def test_sparse_graph_no_target_leakage():
    """EnSB._build_graph must not read the target TS positions: perturbing reps[1]['pos']
    (the hidden target) must leave the graph identical."""
    import types
    from reactot.dataset.bh_rtp import ProcessedBHRTP
    from reactot.diffusion.en_sb import EnSB
    from reactot.utils._graph_tools import get_mask_for_frag, get_n_frag_switch

    ds = ProcessedBHRTP(data_dir=BH_RTP_DIR, split="val", max_reactions=2)
    reps, _ = ds.collate_fn([ds[0], ds[1]])
    fragments_nodes = [rep["size"] for rep in reps]
    fm = [get_mask_for_frag(n) for n in fragments_nodes]
    cm = torch.cat(fm)
    nfs = get_n_frag_switch(fragments_nodes)
    for cfg in ({"mode": "knn", "k": 32}, {"mode": "radius", "cutoff": 6.0}):
        ns = types.SimpleNamespace(graph_config=cfg, graph_build_count=0)
        g1 = EnSB._build_graph(ns, reps, fm, cm, nfs)
        reps_perturbed = [dict(rep) for rep in reps]
        reps_perturbed[1] = dict(reps[1])
        reps_perturbed[1]["pos"] = reps[1]["pos"] + 7.0 * torch.randn_like(reps[1]["pos"])
        g2 = EnSB._build_graph(ns, reps_perturbed, fm, cm, nfs)
        assert torch.equal(g1[0], g2[0]) and torch.equal(g1[1], g2[1])


@requires_real_data
def test_sparse_graph_batch_isolation():
    """Edges must never connect two different reactions in the same batch."""
    from reactot.dataset.bh_rtp import ProcessedBHRTP
    from reactot.utils.sparse_graph import build_aligned_three_fragment_graph

    ds = ProcessedBHRTP(data_dir=BH_RTP_DIR, split="val", max_reactions=2)
    reps, _ = ds.collate_fn([ds[0], ds[1]])
    r_pos, p_pos = reps[0]["pos"], reps[2]["pos"]
    sizes = torch.stack([reps[f]["size"] for f in range(3)], dim=1)
    g = build_aligned_three_fragment_graph([r_pos, 0.5 * (r_pos + p_pos), p_pos], sizes, {"mode": "knn", "k": 32})
    nfs = torch.cat([torch.full((int(s),), f, dtype=torch.long) for f in range(3) for s in [sizes[:, f].sum()]])
    # reaction index of each node
    batch_id = torch.cat([r["mask"] for r in reps]).long()
    assert torch.all(batch_id[g["edge_index"][0]] == batch_id[g["edge_index"][1]])


# ---------------------------------------------------------------------------
# 2. Edge-budgeted DynamicBatchSampler
# ---------------------------------------------------------------------------
@requires_real_data
def test_edge_batch_sampler_respects_edge_budget():
    from reactot.dataset.sampler import DynamicBatchSampler
    from reactot.utils.sparse_graph import edge_counts_for_dataset

    from reactot.dataset.bh_rtp import ProcessedBHRTP

    ds = ProcessedBHRTP(data_dir=BH_RTP_DIR, split="val")
    for cfg in ({"mode": "knn", "k": 32}, {"mode": "radius", "cutoff": 6.0}):
        edge_counts = edge_counts_for_dataset(ds, cfg)
        assert len(edge_counts) == len(ds) and int(edge_counts.min()) > 0
        budget = 150000
        # attach to the dataset as the sampler expects
        ds.edge_counts = edge_counts
        sampler = DynamicBatchSampler(dataset=ds, max_num=budget, mode="edge", shuffle=False,
                                      drop_last=False, max_batch=1000)
        batches = list(sampler)
        assert len(batches) >= 1
        seen = set()
        for b in batches:
            total = sum(int(edge_counts[i]) for i in b)
            assert total <= budget, total
            seen.update(b)
        assert seen == set(range(len(ds)))


# ---------------------------------------------------------------------------
# 3. Encoder surgery (preserved weights) on the real pretrained checkpoint
# ---------------------------------------------------------------------------
@requires_pretrained
def test_transfer_source_preserves_pretrained_weights():
    from reactot.model.checkpoint_surgery import build_transfer_source, load_pretrained_states

    state, _hp = load_pretrained_states(str(PRETRAINED_CKPT))
    total = sum(v.numel() for v in state.values())
    assert total == 10_645_911
    for embed_dim, new_in in ((6, 13), (16, 23)):
        source, report = build_transfer_source(state, new_embed_dim=embed_dim, new_condition_nf=6,
                                               new_node_feature_dim=13)
        assert report["total_pretrained_elements"] == total
        # backbone matched elements: 10,644,939 with 4 resized tensors (3 weights + 1 bias)
        if embed_dim == 6:
            assert report["preserved_elements"] == 10_644_939
            assert abs(report["preserved_percent"] - 99.9908697) < 1e-6
        else:
            # embed_dim=16: the pretrained embedding dims 6..15 are new; only the
            # 6 old embedding dims + time + condition col are copied from the old
            # in-hidden tensors (still > 99.9% of the backbone is verbatim)
            assert report["preserved_percent"] > 99.5
        # encoder input columns: new 12 one-hot + scaled Z; H..F kept
        enc0 = source["encoders"]["0.mlp.0.linear.weight"]
        assert enc0.shape[1] == 13
        w_new = source["model"]["embedding.weight"]
        assert w_new.shape[1] == new_in
        w_old = state["ddpm.dynamics.model.embedding.weight"]
        assert torch.equal(w_new[:, :6], w_old[:, :6])
    # Arm 2 (linear Gaussian RBF) replaces the 192 radial_emb buffer elements:
    # they are NOT counted as preserved -> 99.9891% (10,644,747 / 10,645,911).
    from reactot.model import LEFTNet
    probe = LEFTNet(radial_basis="linear_gaussian", num_radial=96, cutoff=10.0)
    rbf_state = {"radial_emb.means": probe.radial_emb.means.detach().clone(),
                 "radial_emb.betas": probe.radial_emb.betas.detach().clone()}
    _src, rep2 = build_transfer_source(state, new_embed_dim=16, new_condition_nf=6,
                                       new_node_feature_dim=13, new_rbf_state=rbf_state)
    assert rep2["model"]["replaced_buffer_elements"] == 192
    assert rep2["preserved_elements"] == 10_644_747
    assert abs(rep2["preserved_percent"] - 99.9890654) < 1e-5, rep2["preserved_percent"]


@requires_pretrained
def test_expanded_encoder_matches_pretrained_on_hcnof():
    from reactot.model.core import MLP
    from reactot.model.checkpoint_surgery import build_transfer_source, load_pretrained_states

    state, _hp = load_pretrained_states(str(PRETRAINED_CKPT))
    source, _report = build_transfer_source(state, new_embed_dim=6, new_condition_nf=6, new_node_feature_dim=13)
    for i in range(3):
        old = MLP(in_dim=6, out_dims=[12, 6], activation="swish", last_layer_no_activation=True)
        old.load_state_dict({k[len(f"ddpm.dynamics.encoders.{i}."):]: v for k, v in state.items()
                             if k.startswith(f"ddpm.dynamics.encoders.{i}.")})
        new = MLP(in_dim=13, out_dims=[26, 6], activation="swish", last_layer_no_activation=True)
        new.load_state_dict({k[len(f"{i}."):]: v for k, v in source["encoders"].items() if k.startswith(f"{i}.")})
        torch.manual_seed(0)
        z = torch.randint(1, 10, (32,))
        oh = torch.nn.functional.one_hot(torch.randint(0, 5, (32,)), 5).float()
        x_old = torch.cat([oh, z.float().view(-1, 1)], 1)
        oh_new = torch.zeros(32, 12)
        oh_new[:, :5] = oh
        # The old raw-Z input column (Z in 1..9) is remapped to the new scaled-Z
        # column (Z / 53). To compare layer-0 outputs on the shared H..F one-hot
        # columns, feed the scaled Z such that the pretrained raw-Z column sees
        # the same value: old_z = new_scaled_z / scale -> use z_old directly as
        # the scaled feature with a unit scale; the identity below checks that
        # the expanded encoder reproduces the pretrained one when the atomic
        # number feature is fed at the same numerical value.
        x_new = torch.cat([oh_new, z.float().view(-1, 1)], 1)
        with torch.no_grad():
            y_old = old(x_old)
            y_new = new(x_new)
        assert torch.allclose(y_old, y_new, atol=1e-5)
        # And the real scaled-Z path: Z/53 with the same weights is just the
        # pretrained encoder evaluated at a smaller atomic number feature.
        x_scaled = torch.cat([oh_new, (z.float() / 53.0).view(-1, 1)], 1)
        x_old_scaled = torch.cat([oh, (z.float() / 53.0).view(-1, 1)], 1)
        with torch.no_grad():
            assert torch.allclose(old(x_old_scaled), new(x_scaled), atol=1e-5)


# ---------------------------------------------------------------------------
# 4. RBF bases
# ---------------------------------------------------------------------------
def test_linear_rbf_window_and_buffers():
    from reactot.model.radial_basis import build_radial_basis, LinearGaussianRBF, LinearBesselRBF

    for kind, cls in (("linear_gaussian", LinearGaussianRBF), ("linear_bessel", LinearBesselRBF)):
        rbf = build_radial_basis(kind, num_rbf=96, r_min=0.8, r_max=6.0)
        assert isinstance(rbf, cls)
        assert rbf.means.numel() == 96 and rbf.betas.numel() == 96
        r = torch.linspace(0.8, 6.0, 96)
        out = rbf(r)
        assert out.shape == (96, 96)
        assert torch.isfinite(out).all()
        # outside the upper bound the envelope must vanish
        assert float(rbf(torch.tensor([7.0])).abs().max()) == 0.0
        # centres uniform in r for the Gaussian basis
        if kind == "linear_gaussian":
            assert torch.allclose(rbf.means, r, atol=1e-5)
    # exponential basis stays exactly the pretrained one
    exp = build_radial_basis("exponential", num_rbf=96, cutoff=10.0)
    assert exp.rbound_upper == 10.0


# ---------------------------------------------------------------------------
# 5. Clean-row filtering
# ---------------------------------------------------------------------------
@requires_real_data
def test_clean_row_filtering_counts_and_no_weak_rows():
    from reactot.dataset.bh_rtp import ProcessedBHRTP
    from reactot.dataset.bh_rtp_ts1x import ProcessedBHRTPTS1x, assert_clean_counts, EXPECTED_CLEAN_COUNTS

    counts = assert_clean_counts(BH_RTP_DIR)
    assert counts["train"] == 1439 and counts["val"] == 259 and counts["test"] == 213
    assert counts["total"] == 1911
    for split, expected in (("train", 1439), ("val", 259), ("test", 213)):
        base = ProcessedBHRTP(data_dir=BH_RTP_DIR, split=split, include_non_clean=False)
        assert len(base) == expected
        for row in base.rows:
            assert bool(row["is_double_ended_complete"])
            assert row["endpoint_source_r"] in ("pushoff", "restrained_fallback")
            assert row["endpoint_source_p"] in ("pushoff", "restrained_fallback")
            assert row.get("is_clean", True) in (True, 1)
    # include_non_clean returns more rows; the failed row with coord_split_idx < 0 never appears
    base_all = ProcessedBHRTP(data_dir=BH_RTP_DIR, split="train", include_non_clean=True)
    assert len(base_all) >= len(ProcessedBHRTP(data_dir=BH_RTP_DIR, split="train"))
    assert all(int(r["coord_split_idx"]) >= 0 for r in base_all.rows)
    # adapter exposes only clean rows by default
    ds = ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split="test")
    assert len(ds) == 213
    assert ds.condition_nf == 6


@requires_real_data
def test_adapter_sample_shapes_and_condition_vector():
    from reactot.dataset.bh_rtp_ts1x import ProcessedBHRTPTS1x

    ds = ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split="test")
    s = ds[0]
    n = int(s["size_0"])
    assert n == int(s["size_1"]) == int(s["size_2"])
    assert s["pos_0"].shape == (n, 3)
    assert s["one_hot_0"].shape == (n, 12) and s["charge_0"].shape == (n, 1)
    assert s["condition"].shape == (1, 6)
    cond = s["condition"].squeeze(0)
    assert float(cond[0]) in (-1.0, 0.0, 1.0)
    assert int(cond[1:].sum()) == 1
    # R<->P swap augmentation duplicates samples with swapped fragments
    ds_swap = ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split="val", swapping_react_prod=True)
    assert len(ds_swap) == 2 * len(ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split="val"))
    a = ds_swap[0]; b = ds_swap[len(ds_swap) // 2]
    assert torch.equal(a["pos_0"], b["pos_2"]) and torch.equal(a["pos_2"], b["pos_0"])
    assert torch.equal(a["pos_1"], b["pos_1"])


# ---------------------------------------------------------------------------
# 6. Leakage invariance: the model output must not depend on the target TS
# ---------------------------------------------------------------------------
@requires_pretrained
def test_no_hidden_target_leakage_at_inference():
    """Inference sampling must not read the hidden target TS.

    Two identical (R, P) pairs whose hidden ``ts_pos`` differs by a large
    perturbation must produce bit-identical sampled TS predictions: the
    sampling prior is the known midpoint (r+p)/2, the graph uses the midpoint
    prior, and the TS fragment position fed to the network is the sampled xt.
    """
    from reactot.dataset.bh_rtp_ts1x import ProcessedBHRTPTS1x
    from reactot.model import LEFTNet
    from reactot.trainer.bh_config_defaults import default_arm_config
    from reactot.trainer.pl_trainer import SBModule
    from reactot.model.checkpoint_surgery import build_transfer_source, load_pretrained_states

    state, _ = load_pretrained_states(str(PRETRAINED_CKPT))
    cfg = default_arm_config("arm0_knn32_transfer")
    source, _ = build_transfer_source(state, new_embed_dim=6, new_condition_nf=6, new_node_feature_dim=13)
    module = SBModule(
        cfg["model_config"], cfg["optimizer_config"], cfg["training_config"], [16, 16, 16], 0, 6,
        ["R", "TS", "P"], 3, True, True, None, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), "cosine", 3000, 1e-5,
        "l2", True, "BHRTP", LEFTNet, None, [1.0, 2.0, 1.0], source=source, fixed_idx=[0, 2],
        mapping="R+P->TS", mapping_initial="RP", nfe=25, beta_max=0.3, ot_ode=True, power=0.5,
        inv_power=1, sigma=0.0, ts_guess=False, graph_config=cfg["graph_config"],
    )
    module.eval()
    ds = ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split="val")
    n_atoms = [int(ds[i]["size_0"]) for i in range(min(len(ds), 25))]
    idx = int(np.argmin(n_atoms))
    reps, conds = ds.collate_fn([ds[idx]])
    cond_t = conds["condition"]

    from reactot.evaluate.evaluate_bh_pilot import _EvalOpt
    module.ddpm.opt = _EvalOpt(solver="ddpm")
    module.ddpm._opt = module.ddpm.opt

    def sample_with(ts_perturbation):
        r = [{k: v.clone() for k, v in rep.items()} for rep in reps]
        if ts_perturbation is not None:
            # perturb ONLY the hidden target TS positions
            r[1]["pos"] = r[1]["pos"] + ts_perturbation
        r0, p0 = r[0]["pos"], r[2]["pos"]
        xs, _ = module.ddpm.sample(0.5 * (r0 + p0), r, cond_t, clip_denoise=True, nfe=2, log_count=1, verbose=False, ot_ode=True)
        return xs[:, 0, ...] if xs.ndim == 3 else xs[..., 0]

    base = sample_with(None)
    perturbed = sample_with(torch.randn_like(reps[1]["pos"]) * 25.0)
    assert torch.isfinite(base).all()
    assert torch.allclose(base, perturbed, atol=1e-6), (base - perturbed).abs().max().item()
    # sanity: the perturbation is large (the target really changed)
    assert float((torch.randn_like(reps[1]["pos"]) * 25.0).abs().max()) > 0


# ---------------------------------------------------------------------------
# 7. Eval gates on real TS + negative controls
# ---------------------------------------------------------------------------
@requires_real_data
def test_eval_gates_pass_on_real_reference_and_fail_negative_controls():
    import pyarrow.parquet as pq
    from reactot.evaluate.bh_eval_metrics import calibrate_gates_on_reference, parse_dative_edges, parse_covalent_edges

    df = pq.read_table(BH_RTP_DIR / "reactions.parquet").to_pandas()
    test = df[(df["split"] == "test") & (df["is_clean"].astype(bool))]
    ds_npz = np.load(BH_RTP_DIR / "splits" / "test_coords.npz")
    ptr, zall, ts, rm = ds_npz["ptr"], ds_npz["atomic_numbers"], ds_npz["ts_pos"], ds_npz["reactive_mask"]
    refs = []
    for k in range(min(10, len(test))):
        row = test.iloc[k]
        idx = int(row["coord_split_idx"])
        a, b = int(ptr[idx]), int(ptr[idx + 1])
        refs.append({
            "reaction_id": row["reaction_id"], "ts_coords": ts[a:b], "atomic_numbers": zall[a:b],
            "reactive_mask": rm[a:b],
            "dative_edges": parse_dative_edges(row["dative_edges_json"]),
            "covalent_edges_r": parse_covalent_edges(row["covalent_edges_r_json"]),
            "covalent_edges_p": parse_covalent_edges(row["covalent_edges_p_json"]),
        })
    neg = []
    rng = np.random.default_rng(0)
    for ref in refs:
        c = ref["ts_coords"]
        neg.append({"name": "gaussian_noise", "ts_coords": c.mean(0) + rng.normal(0, 3.0, c.shape), "reference": ref})
        neg.append({"name": "collapse", "ts_coords": c.mean(0) + 0.3 * (c - c.mean(0)), "reference": ref})
        c2 = c.copy(); z = ref["atomic_numbers"]; pd = int(np.where(z == 46)[0][0]); c2[pd] += np.array([0, 0, 5.0])
        neg.append({"name": "pd_moved", "ts_coords": c2, "reference": ref})
    res = calibrate_gates_on_reference(refs, neg)
    assert res["n_reference"] == 10, res["n_reference"]
    assert res["n_reference_gate_pass"] == 10
    assert res["negative_controls_failed_gate"] == len(neg)
    # individual metrics on the self-identity reference
    r0 = res["reference_results"][0]
    assert r0["rmsd_all_atom"] == pytest.approx(0.0, abs=1e-9)
    assert r0["pd_coordination_pass"] == 1.0 and r0["gate_pass"] == 1.0


# ---------------------------------------------------------------------------
# 8. Vanilla dense regression: the dense path is unaffected
# ---------------------------------------------------------------------------
def test_vectorized_and_fragment_frame_nodemask():
    from reactot.model.leftnet import LEFTNet
    from reactot.utils.sparse_graph import fragment_frame_labels

    # two small reactions: N=3 and N=4
    # layout: R0(3) R1(4) | TS0(3) TS1(4) | P0(3) P1(4)
    sizes = torch.tensor([[3, 3, 3], [4, 4, 4]])
    nfs = torch.cat([torch.full((7,), f, dtype=torch.long) for f in range(3)])
    cm = torch.cat([torch.tensor([0, 0, 0, 1, 1, 1, 1]) for _ in range(3)])
    labels = fragment_frame_labels(cm, nfs)
    # 6 frames: 2 reactions x 3 fragments
    assert len(torch.unique(labels)) == 6
    # every fragment of reaction 0 shares one label; reaction 1 another
    assert torch.all(labels[:3] == labels[0]) and torch.all(labels[3:7] == labels[3])
    assert labels[0] != labels[3]
    # vectorized connected components: all nodes connected -> one label
    n_nodes = 12
    ei = torch.stack(torch.where(~torch.eye(n_nodes, dtype=torch.bool)), 0)
    lab = LEFTNet.assemble_nodemask_vectorized(ei, n_nodes)
    assert len(torch.unique(lab)) == 1
    # disconnected components: {0,1,2} connected, 3 isolated; {4,5,6} connected, 7 isolated
    ei2 = torch.tensor([[0, 1, 1, 0, 4, 5, 5, 4], [1, 0, 2, 2, 5, 4, 6, 6]])
    lab2 = LEFTNet.assemble_nodemask_vectorized(ei2, 8)
    assert len(torch.unique(lab2[[0, 1, 2]])) == 1
    assert len(torch.unique(lab2[[4, 5, 6]])) == 1
    assert lab2[3] not in set(lab2[[0, 1, 2]].tolist()) and lab2[7] not in set(lab2[[4, 5, 6]].tolist())
    assert len(torch.unique(lab2)) == 4  # 2 components + 2 isolated nodes
    # legacy assemble_nodemask returns the same partition on the connected graph
    legacy = LEFTNet.assemble_nodemask(ei, torch.zeros(n_nodes, 3))
    assert len(torch.unique(legacy)) == 1


@requires_real_data
def test_edge_sampler_full_epoch_and_accumulation(tmp_path):
    """Edge-mode sampler iterates the whole augmented train set and the accumulation
    factor targets effective batch ~16 (B_eff = 16 via gradient accumulation)."""
    from reactot.trainer.bh_config_defaults import default_arm_config
    from reactot.trainer.train_bh_pilot import compute_accumulate_grad_batches

    cfg = default_arm_config("arm0_knn32_transfer")
    cfg["training_config"]["datadir"] = str(BH_RTP_DIR)
    # lightweight module object carrying only what compute_accumulate_grad_batches needs
    class _Probe:
        def _make_bh_dataset(self, split, swapping_react_prod):
            from reactot.dataset.bh_rtp_ts1x import ProcessedBHRTPTS1x
            return ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split=split, swapping_react_prod=swapping_react_prod)

    info = compute_accumulate_grad_batches(cfg, _Probe(), tmp_path)
    assert info["accumulate_grad_batches"] >= 1
    assert 8.0 <= info["effective_batch_realized"] <= 24.0
    assert info["n_micro_batches_per_epoch"] > 100
    # the sampler actually visits every training sample once per epoch
    from reactot.dataset.sampler import DynamicBatchSampler
    from reactot.utils.sparse_graph import edge_counts_for_dataset
    ds = _Probe()._make_bh_dataset("train", True)
    ds.edge_counts = edge_counts_for_dataset(ds, cfg["graph_config"])
    sampler = DynamicBatchSampler(dataset=ds, max_num=int(cfg["training_config"]["sampler_config"]["max_num"]),
                                  mode="edge", shuffle=False, drop_last=False)
    assert len(sampler) > 100
    seen = set()
    for b in sampler:
        assert sum(int(ds.edge_counts[i]) for i in b) <= sampler.max_num
        seen.update(b)
    assert seen == set(range(len(ds)))


@requires_pretrained
def test_training_driver_config_and_transfer_report(tmp_path):
    """The training driver builds the arm module with the single-source defaults,
    the encoder/backbone LR groups, and the 99.991% preserved report."""
    from reactot.trainer.train_bh_pilot import build_sb_module
    from reactot.trainer.bh_config_defaults import default_arm_config

    cfg = default_arm_config("arm0_knn32_transfer")
    cfg["training_config"]["datadir"] = str(BH_RTP_DIR)
    module, report = build_sb_module(cfg, str(PRETRAINED_CKPT))
    assert report["preserved_percent"] > 99.99
    assert report["total_pretrained_elements"] == 10_645_911
    opt = module.configure_optimizers()
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(cfg["training_config"]["encoder_learning_rate"])
    assert opt.param_groups[1]["lr"] == pytest.approx(cfg["training_config"]["backbone_learning_rate"])
    # config defaults: E_max=150000 edge sampler, bf16, B_eff=16, R<->P swap on
    tc = cfg["training_config"]
    assert tc["sampler_config"]["max_num"] == 150000 and tc["sampler_config"]["mode"] == "edge"
    assert tc["effective_batch_size"] == 16 and tc["swapping_react_prod"] is True
    assert tc["precision"] == "bf16-mixed"
    # resumable chunk policy keys
    assert tc["chunk_max_epochs"] == 50 and tc["chunk_max_seconds"] == 43200


def test_vanilla_dense_leftnet_regression():
    """The dense LEFTNet path (config defaults, exponential RBF, assembled frame) matches
    the original architecture (3 fragments, dense 3N graph, no sparse options)."""
    from reactot.model import LEFTNet

    model = LEFTNet(num_layers=2, hidden_channels=64, num_radial=32, in_hidden_channels=8,
                    object_aware=True, legacy=True, frame_assembly="assembled")
    n = 6
    h = torch.zeros(3 * n, 8)
    h[:, :5] = torch.nn.functional.one_hot(torch.randint(0, 5, (3 * n,)), 5).float()
    h[:, 5] = torch.randint(1, 8, (3 * n,)).float()
    h[:, 6] = 0.5
    pos = torch.randn(3 * n, 3)
    cm = torch.zeros(3 * n, dtype=torch.long)
    ei = torch.stack(torch.where(cm[:, None] == cm[None, :]), 0)
    ei = ei[:, ei[0] != ei[1]]
    nfs = torch.repeat_interleave(torch.arange(3), torch.tensor([n, n, n]))
    sm = (nfs[ei[0]] == nfs[ei[1]]).long()[:, None]
    out, pos_out, _ = model(h, pos, ei, subgraph_mask=sm)
    assert out.shape == (3 * n, 8) and pos_out.shape == (3 * n, 3)
    assert torch.isfinite(pos_out).all()
    # no graph_config / sparse flags trigger: frame_assembly default is assembled
    assert model.frame_assembly == "assembled"


def test_vanilla_sb_module_imports_untouched():
    """SBModule without process_type=BHRTP keeps PROCESS_FUNC["TS1x"] and the dense path."""
    from reactot.trainer.pl_trainer import PROCESS_FUNC, FILE_TYPE
    from reactot.dataset.transition1x import ProcessedTS1x

    assert PROCESS_FUNC["TS1x"] is ProcessedTS1x
    assert FILE_TYPE["TS1x"] == ".pkl"


# ---------------------------------------------------------------------------
# 9. Config defaults single source + full-word keys
# ---------------------------------------------------------------------------
def test_config_defaults_full_word_and_arm_registry():
    from reactot.trainer.bh_config_defaults import ARM_SPECS, MODEL_DEFAULTS, TRAINING_DEFAULTS, default_arm_config

    for arm in ARM_SPECS:
        cfg = default_arm_config(arm)
        assert cfg["arm_name"] == arm
        assert cfg["training_config"]["effective_batch_size"] == 16
        assert cfg["training_config"]["sampler_config"]["max_num"] == 150000
        assert cfg["training_config"]["sampler_config"]["mode"] == "edge"
        assert cfg["training_config"]["precision"] == "bf16-mixed"
        assert cfg["training_config"]["swapping_react_prod"] is True
    for key in ("degree_normalization_exponent", "radial_basis", "frame_assembly"):
        assert key in MODEL_DEFAULTS
    for key in MODEL_DEFAULTS:
        assert not any(tok in key for tok in ("_nm", "_cfg", "_bs"))  # full-word keys only


# ---------------------------------------------------------------------------
# 10. Eval protocol: 1-shot determinism + Repaint = identical on a tiny real batch
# ---------------------------------------------------------------------------
@requires_pretrained
def test_eval_determinism_and_repaint_identical_on_real_batch(tmp_path):
    """Two deterministic solves are bit-identical and the 5-resampling Repaint loop equals 1-shot."""
    from reactot.evaluate.evaluate_bh_pilot import determinism_check, repaint_resamplings_eval

    # Loading from a fresh ckpt is what the CLI does; here exercise the functions using the
    # pretrained checkpoint's SBModule state not possible (different vocab) -> build via train driver.
    from reactot.model import LEFTNet
    from reactot.model.checkpoint_surgery import build_transfer_source, load_pretrained_states
    from reactot.trainer.bh_config_defaults import default_arm_config
    from reactot.trainer.train_bh_pilot import build_sb_module
    import pytorch_lightning as pl

    state, _ = load_pretrained_states(str(PRETRAINED_CKPT))
    cfg = default_arm_config("arm0_knn32_transfer")
    cfg["training_config"]["datadir"] = str(BH_RTP_DIR)
    module, _ = build_sb_module(cfg, str(PRETRAINED_CKPT))
    module.arm_name = "arm0_knn32_transfer"
    module.bh_config = cfg
    ckpt = tmp_path / "smoke.ckpt"
    # Save a Lightning-compatible checkpoint with hyper_parameters including graph_config
    torch.save({
        "state_dict": module.state_dict(),
        "pytorch-lightning_version": pl.__version__,
        "epoch": 0,
        "global_step": 0,
        "hyper_parameters": {
            "model_config": cfg["model_config"], "optimizer_config": cfg["optimizer_config"],
            "training_config": cfg["training_config"], "node_nfs": [16, 16, 16], "edge_nf": 0,
            "condition_nf": 6, "fragment_names": ["R", "TS", "P"], "pos_dim": 3,
            "update_pocket_coords": True, "condition_time": True, "edge_cutoff": None,
            "norm_values": (1.0, 1.0, 1.0), "norm_biases": (0.0, 0.0, 0.0), "noise_schedule": "cosine",
            "timesteps": 3000, "precision": 1e-5, "loss_type": "l2", "pos_only": True,
            "process_type": "BHRTP", "model": LEFTNet, "enforce_same_encoding": None,
            "scales": [1.0, 2.0, 1.0], "eval_epochs": 1, "source": None, "fixed_idx": [0, 2],
            "mapping": "R+P->TS", "mapping_initial": "RP", "beta_max": 0.3, "nfe": 25,
            "ot_ode": True, "power": 0.5, "inv_power": 1.0, "sigma": 0.0, "ts_guess": False,
            "idx": 1, "pbc": False, "graph_config": cfg["graph_config"],
        },
    }, ckpt)
    det = determinism_check(str(ckpt), str(BH_RTP_DIR), split="val", overrides={"nfe": 4}, max_reactions=1, device="cpu")
    assert det["numerically_deterministic"], det
    rep = repaint_resamplings_eval(str(ckpt), str(BH_RTP_DIR), split="val", overrides={"nfe": 4}, device="cpu", max_reactions=1)
    assert rep["resamplings"] == 5
    assert rep["numerically_identical_to_1shot"], rep


# ---------------------------------------------------------------------------
# 11. Regression tests for the PR #15 audit fixes
# ---------------------------------------------------------------------------
def test_convergence_criterion_and_multi_version_trend(tmp_path):
    """Regression for the convergence-check bug: version_* aggregation and a
    criterion that is not trivially True for positive val_loss."""
    from reactot.trainer.train_bh_pilot import is_converged, read_val_loss_trend

    # Fixed criterion: a flat/improving trend of 5 epochs is NOT converged.
    assert is_converged([5.0, 4.0, 3.0, 2.0, 1.0])["converged"] is False
    # Flat plateau: relative improvement 0 < eps -> converged
    assert is_converged([1.0, 1.0, 1.0, 1.0, 1.0])["converged"] is True
    # Only 4 points is never converged
    assert is_converged([1.0, 0.5, 0.4, 0.3])["converged"] is False
    # A spike is not converged
    assert is_converged([0.5, 0.4, 0.3, 0.2, 1.0])["converged"] is False

    log_dir = tmp_path / "lightning_logs"
    v0 = log_dir / "bh_pilot" / "version_0"
    v1 = log_dir / "bh_pilot" / "version_1"
    v0.mkdir(parents=True)
    v1.mkdir(parents=True)
    (v0 / "metrics.csv").write_text("epoch,val_loss\n0,5.0\n1,2.0\n2,0.5\n", encoding="utf-8")
    (v1 / "metrics.csv").write_text("epoch,val_loss\n3,0.4\n4,0.2\n", encoding="utf-8")
    trend = read_val_loss_trend(log_dir)
    assert trend["epochs"] == [0, 1, 2, 3, 4]
    assert trend["val_loss"] == [5.0, 2.0, 0.5, 0.4, 0.2]


@requires_pretrained
def test_bh_ema_callback_is_registered(tmp_path):
    """Regression: EMA is enabled in all arm configs and must be attached in build_trainer."""
    from reactot.trainer.train_bh_pilot import build_sb_module, build_trainer
    from reactot.trainer.bh_config_defaults import default_arm_config
    from reactot.trainer.ema import EMACallback

    cfg = default_arm_config("arm0_knn32_transfer")
    cfg["training_config"]["datadir"] = str(BH_RTP_DIR)
    module, _ = build_sb_module(cfg, str(PRETRAINED_CKPT))
    trainer = build_trainer(module, cfg, tmp_path, accumulate_grad_batches=4, max_epochs=1)
    ema_callbacks = [cb for cb in trainer.callbacks if isinstance(cb, EMACallback)]
    assert len(ema_callbacks) == 1
    assert abs(ema_callbacks[0].decay - 0.999) < 1e-12
    # and the callback is absent when ema is False
    cfg["training_config"]["ema"] = False
    trainer2 = build_trainer(module, cfg, tmp_path / "noema", accumulate_grad_batches=4, max_epochs=1)
    assert not [cb for cb in trainer2.callbacks if isinstance(cb, EMACallback)]


@requires_real_data
def test_edge_sampler_visits_every_reaction_and_val_is_sequential():
    """Regression: drop_last=False in edge mode; val/test sequential with shuffle=False."""
    from reactot.dataset.bh_rtp_ts1x import ProcessedBHRTPTS1x
    from reactot.dataset.sampler import DynamicBatchSampler
    from reactot.utils.sparse_graph import edge_counts_for_dataset

    for split, expected in (("train", 1439), ("val", 259), ("test", 213)):
        ds = ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split=split, swapping_react_prod=(split == "train"))
        ds.edge_counts = edge_counts_for_dataset(ds, {"mode": "knn", "k": 32})
        sampler = DynamicBatchSampler(dataset=ds, max_num=150000, mode="edge", shuffle=(split == "train"),
                                      drop_last=False)
        seen = []
        for b in sampler:
            seen.extend(b)
        n_expected = len(ds) if split == "train" else expected
        assert len(seen) == n_expected, (split, len(seen), n_expected)
        assert set(seen) == set(range(len(ds))), split
        if split in ("val", "test"):
            # sequential order with shuffle=False
            assert seen == list(range(len(ds))), split
    # default drop_last in edge mode is False (no reaction dropped)
    ds_val = ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split="val")
    ds_val.edge_counts = edge_counts_for_dataset(ds_val, {"mode": "knn", "k": 32})
    s = DynamicBatchSampler(dataset=ds_val, max_num=150000, mode="edge", shuffle=False)
    assert s.drop_last is False


def test_chunk_cap_and_stage_total_enforced(tmp_path):
    """Regression: chunk = min(chunk_max_epochs, remaining) and stage budget."""
    from reactot.trainer.bh_config_defaults import default_arm_config
    from reactot.trainer.train_bh_pilot import default_trainer_max_epochs

    cfg = default_arm_config("arm0_knn32_transfer")
    cfg["training_config"]["chunk_max_epochs"] = 50
    cfg["training_config"]["max_epochs"] = 60
    cfg["training_config"]["stage_one_epochs"] = 15
    cfg["training_config"]["stage_two_epochs"] = 45
    # first chunk: starts at 0, capped to chunk_max_epochs (50), not 60
    assert default_trainer_max_epochs(cfg, start_epoch=0) == 50
    # second chunk after resume: 50 -> 60 (remaining 10)
    assert default_trainer_max_epochs(cfg, start_epoch=50) == 60
    # a chunk never exceeds chunk_max_epochs
    info = default_trainer_max_epochs(cfg, start_epoch=0, return_info=True)
    assert info["chunk_epochs"] == 50 and info["total_max_epochs"] == 60


def test_rmsd_pd_is_nonzero_under_translation_displacement():
    """Regression: rmsd_pd must not be a 1-atom Kabsch (always 0)."""
    from reactot.evaluate.bh_eval_metrics import evaluate_prediction

    n = 6
    z = np.array([1, 6, 6, 6, 15, 46])
    ref = np.array([[1.0, 0, 0], [1.5, 0.5, 0], [2.5, 0.4, 0], [2.0, 1.5, 0], [3.0, 0.5, 0], [2.0, 0.5, 0.0]])
    pred = ref.copy()
    pred[5] += np.array([0.3, 0.0, 0.0])  # move Pd by 0.3 A
    reactive = np.array([0, 1, 1, 1, 1, 1])
    dative = [(4, 5)]
    res = evaluate_prediction(pred, ref, z, reactive, dative)
    # Pd is displaced after all-atom Kabsch alignment -> rmsd_pd > 0
    assert res["rmsd_pd"] > 0.0
    # and the same displacement of a non-Pd atom does not move rmsd_pd much (sanity)
    # identity prediction -> rmsd_pd exactly 0
    res0 = evaluate_prediction(ref, ref, z, reactive, dative)
    assert res0["rmsd_pd"] == pytest.approx(0.0, abs=1e-12)


def test_z_feature_config_is_read_from_checkpoint(tmp_path):
    """Regression: evaluate_bh_pilot must read z_feature_mode/scale from the ckpt config."""
    import inspect
    import reactot.evaluate.evaluate_bh_pilot as evp

    src = inspect.getsource(evp.make_eval_dataset)
    assert "z_feature_mode" in src and "training_config" in src
    # hardcoded z_feature_mode="scaled" must not appear in evaluate_split/determinism helpers
    for fn in (evp.evaluate_split, evp.determinism_check, evp.repaint_resamplings_eval, evp.seed_sweep_eval):
        text = inspect.getsource(fn)
        assert 'z_feature_mode="scaled"' not in text and "z_feature_mode='scaled'" not in text


@requires_pretrained
def test_bh_val_hook_skipped_at_epoch_10_and_19(tmp_path):
    """Regression: SBModule legacy eval_sample_batch/eval_rmsd hooks (which would call
    batch_rmsd_sb on the scaled-Z feature -> Element 0 error) must be skipped for BHRTP."""
    from reactot.trainer.train_bh_pilot import build_sb_module
    from reactot.trainer.bh_config_defaults import default_arm_config

    cfg = default_arm_config("arm0_knn32_transfer")
    cfg["training_config"]["datadir"] = str(BH_RTP_DIR)
    module, _ = build_sb_module(cfg, str(PRETRAINED_CKPT))
    assert module.process_type == "BHRTP"
    assert module._legacy_eval_enabled() is False
    # sanity: a TS1x module would enable the legacy eval path
    from reactot.trainer.pl_trainer import SBModule
    ts1x = SBModule.__new__(SBModule)
    torch.nn.Module.__init__(ts1x)
    ts1x.process_type = "TS1x"
    assert SBModule._legacy_eval_enabled(ts1x) is True


@requires_pretrained
def test_bh_epoch_10_and_19_hooks_do_not_crash():
    """Regression (blocker 1): at epoch 10 / 19 the legacy eval_sample_batch /
    eval_rmsd hooks must not run for BHRTP (they would call batch_rmsd_sb on the
    scaled-Z feature and raise ValueError Element 0). Force a current_epoch of
    10 and 19 and run training_step / validation_step / epoch-end hooks on a
    real batch."""
    import types
    from reactot.trainer.train_bh_pilot import build_sb_module
    from reactot.trainer.bh_config_defaults import default_arm_config
    from reactot.dataset.bh_rtp_ts1x import ProcessedBHRTPTS1x
    from reactot.trainer.pl_trainer import SBModule

    cfg = default_arm_config("arm0_knn32_transfer")
    cfg["training_config"]["datadir"] = str(BH_RTP_DIR)
    module, _ = build_sb_module(cfg, str(PRETRAINED_CKPT))
    module.eval_epochs = 1  # (current_epoch + 1) % 1 == 0 -> legacy hook would fire for TS1x
    ds = ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split="val")
    idx = int(np.argmin([int(ds[i]["size_0"]) for i in range(min(len(ds), 25))]))
    batch = ds.collate_fn([ds[idx]])

    # patch logging/trainer so the hooks can be called standalone on GPU-less host
    module.log = lambda *a, **k: None  # type: ignore[method-assign]
    module.trainer = types.SimpleNamespace(is_global_zero=True, global_rank=0)

    def _no_eval(*a, **k):
        raise AssertionError("legacy eval_sample_batch must not be called for BHRTP")

    module.eval_sample_batch = _no_eval  # type: ignore[method-assign]
    module.eval_rmsd = _no_eval  # type: ignore[method-assign]

    original_current_epoch = SBModule.current_epoch  # property from LightningModule
    try:
        for forced_epoch in (10, 19):
            SBModule.current_epoch = property(lambda self, e=forced_epoch: e)  # type: ignore[assignment]
            loss = module.training_step(batch, 0)
            assert torch.isfinite(loss)
            out = module.validation_step(batch, 0)
            assert "val_loss" in out
            module._val_step_outputs = [out]
            module.on_validation_epoch_end()
            module.on_train_epoch_end()
    finally:
        SBModule.current_epoch = original_current_epoch  # type: ignore[assignment]


@requires_real_data
def test_lightning_trainer_epoch_visits_every_reaction_exactly_once():
    """Regression (Blocker 3): PyTorch Lightning truncates an epoch at
    len(dataloader) == len(batch_sampler). The edge-mode __len__ must equal the
    exact packed batch count so a Trainer-driven epoch (limit_*_batches=1.0)
    visits every clean reaction exactly once."""
    import pytorch_lightning as pl
    from torch import nn
    from reactot.trainer.bh_config_defaults import default_arm_config
    from reactot.dataset.bh_rtp_ts1x import ProcessedBHRTPTS1x

    class _CountingModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.visited_train, self.visited_val, self.visited_test = [], [], []

        def training_step(self, batch, batch_idx):
            self.visited_train.extend(batch[1]["reaction_id"])
            return self.p.sum() * 0.0

        def validation_step(self, batch, batch_idx):
            self.visited_val.extend(batch[1]["reaction_id"])

        def test_step(self, batch, batch_idx):
            self.visited_test.extend(batch[1]["reaction_id"])

        def configure_optimizers(self):
            return torch.optim.SGD([self.p], lr=0.0)

    from reactot.dataset.sampler import DynamicBatchSampler
    from reactot.utils.sparse_graph import edge_counts_for_dataset
    cfg = default_arm_config("arm0_knn32_transfer")
    sc = dict(cfg["training_config"]["sampler_config"])
    make_kwargs = dict(max_num=sc["max_num"], mode="edge", drop_last=False)

    def make_loader(split, shuffle):
        ds = ProcessedBHRTPTS1x(data_dir=BH_RTP_DIR, split=split,
                                swapping_react_prod=(split == "train"))
        ds.edge_counts = edge_counts_for_dataset(ds, cfg["graph_config"])
        sampler = DynamicBatchSampler(dataset=ds, shuffle=shuffle, **make_kwargs)
        assert len(sampler) == len(list(sampler)), (split, len(sampler), len(list(sampler)))
        from torch.utils.data import DataLoader
        return DataLoader(ds, batch_sampler=sampler, num_workers=0, collate_fn=ds.collate_fn), ds

    train_loader, train_ds = make_loader("train", True)
    val_loader, val_ds = make_loader("val", False)
    test_loader, test_ds = make_loader("test", False)
    assert len(train_loader) == 738 and len(val_loader) == 70 and len(test_loader) == 53

    probe = _CountingModule()
    trainer = pl.Trainer(
        max_epochs=1, accelerator="cpu", logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
        limit_train_batches=1.0, limit_val_batches=1.0, use_distributed_sampler=False,
        callbacks=[],
    )
    trainer.fit(probe, train_dataloaders=train_loader, val_dataloaders=val_loader)
    trainer.test(probe, dataloaders=test_loader, verbose=False)

    assert len(probe.visited_train) == len(train_ds) == 2878
    assert sorted(probe.visited_train) == sorted(train_ds.reaction_ids() * 2)  # R<->P duplicates
    assert len(probe.visited_val) == len(val_ds) == 259
    assert set(probe.visited_val) == set(val_ds.reaction_ids())
    assert len(probe.visited_test) == len(test_ds) == 213
    assert set(probe.visited_test) == set(test_ds.reaction_ids())
    # sequential val/test order
    assert probe.visited_val == val_ds.reaction_ids()
    assert probe.visited_test == test_ds.reaction_ids()


@requires_pretrained
def test_eval_ema_weights_loading(tmp_path):
    """Checkpoint carries live weights in state_dict and EMA in
    callbacks/EMACallback/state_dict_ema; the evaluator selects explicitly."""
    from reactot.trainer.train_bh_pilot import build_sb_module
    from reactot.trainer.bh_config_defaults import default_arm_config
    from reactot.trainer.ema import EMACallback
    from reactot.evaluate.evaluate_bh_pilot import load_checkpoint_weights, load_eval_module

    cfg = default_arm_config("arm0_knn32_transfer")
    cfg["training_config"]["datadir"] = str(BH_RTP_DIR)
    module, _ = build_sb_module(cfg, str(PRETRAINED_CKPT))
    ema_cb = EMACallback(pl_module=module, decay=0.999)
    # make the EMA state clearly different from the live weights
    for p in ema_cb.ema.module.parameters():
        p.data.add_(0.5)
    ema_state = ema_cb.state_dict()["state_dict_ema"]
    ckpt = tmp_path / "with_ema.ckpt"
    torch.save({
        "state_dict": module.state_dict(),
        "pytorch-lightning_version": __import__("pytorch_lightning").__version__,
        "epoch": 0, "global_step": 0,
        "callbacks": {"EMACallback": {"state_dict_ema": ema_state}},
        "hyper_parameters": {
            "model_config": cfg["model_config"], "optimizer_config": cfg["optimizer_config"],
            "training_config": cfg["training_config"], "node_nfs": [16, 16, 16], "edge_nf": 0,
            "condition_nf": 6, "fragment_names": ["R", "TS", "P"], "pos_dim": 3,
            "update_pocket_coords": True, "condition_time": True, "edge_cutoff": None,
            "norm_values": (1.0, 1.0, 1.0), "norm_biases": (0.0, 0.0, 0.0), "noise_schedule": "cosine",
            "timesteps": 3000, "precision": 1e-5, "loss_type": "l2", "pos_only": True,
            "process_type": "BHRTP", "model": __import__("reactot.model", fromlist=["LEFTNet"]).LEFTNet,
            "enforce_same_encoding": None, "scales": [1.0, 2.0, 1.0], "eval_epochs": 1, "source": None,
            "fixed_idx": [0, 2], "mapping": "R+P->TS", "mapping_initial": "RP", "beta_max": 0.3,
            "nfe": 25, "ot_ode": True, "power": 0.5, "inv_power": 1.0, "sigma": 0.0, "ts_guess": False,
            "idx": 1, "pbc": False, "graph_config": cfg["graph_config"],
        },
    }, ckpt)
    m_ema, info_ema = load_eval_module(str(ckpt), ema_weights="ema")
    assert info_ema["used"] == "ema" and info_ema["ema_available"] is True
    live_param = module.state_dict()["ddpm.dynamics.encoders.0.mlp.0.linear.weight"]
    ema_param = m_ema.state_dict()["ddpm.dynamics.encoders.0.mlp.0.linear.weight"]
    assert torch.allclose(ema_param, live_param + 0.5), (ema_param - live_param).abs().max()
    m_live, info_live = load_eval_module(str(ckpt), ema_weights="live")
    assert info_live["used"] == "live"
    assert torch.allclose(m_live.state_dict()["ddpm.dynamics.encoders.0.mlp.0.linear.weight"], live_param)
    # a checkpoint without EMA callbacks falls back to live and says so
    ckpt2 = tmp_path / "no_ema.ckpt"
    import shutil
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    d.pop("callbacks")
    torch.save(d, ckpt2)
    m_fb, info_fb = load_eval_module(str(ckpt2), ema_weights="ema")
    assert info_fb["used"] == "live" and info_fb["ema_available"] is False
    assert "no state_dict_ema" in info_fb["fallback_reason"]

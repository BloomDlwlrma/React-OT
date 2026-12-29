"""Regression tests for the PL 2.4.0 migration and repo hygiene changes (#8).

Run with ``pytest tests/test_pl2_and_hygiene.py``.
"""
from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_DIR = REPO_ROOT / "reactot" / "trainer"


# ---------------------------------------------------------------------------
# Static source helpers (do not require the full dependency stack)
# ---------------------------------------------------------------------------

def _iter_py_files():
    # Package modules plus top-level scripts only (never tests/ or build output).
    for path in (REPO_ROOT / "reactot").rglob("*.py"):
        if path.is_file() and "site-packages" not in path.parts:
            yield path
    for path in REPO_ROOT.glob("*.py"):
        if path.is_file():
            yield path


def _parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_no_ipdb_or_debug_hooks_in_source():
    hits = []
    for path in _iter_py_files():
        src = path.read_text(encoding="utf-8", errors="ignore")
        if "ipdb" in src or "set_trace" in src:
            hits.append(str(path))
    assert hits == [], f"ipdb remnants found: {hits}"


def test_legacy_epoch_end_hooks_absent():
    bad = []
    for path in _iter_py_files():
        tree = _parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "validation_epoch_end",
                "training_epoch_end",
                "test_epoch_end",
            ):
                bad.append(f"{path}:{node.lineno}:{node.name}")
    assert bad == [], f"PL 1.x epoch hooks still present: {bad}"


def test_configure_gradient_clipping_signature():
    """PL 2.x calls configure_gradient_clipping(optimizer, gradient_clip_val=..., gradient_clip_algorithm=...)."""
    bad = []
    for path in _iter_py_files():
        tree = _parse(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "configure_gradient_clipping":
                args = [a.arg for a in node.args.args]
                if "optimizer_idx" in args:
                    bad.append(f"{path}:{node.lineno}")
                if args[:2] != ["self", "optimizer"]:
                    bad.append(f"{path}:{node.lineno}:unexpected positional args {args}")
    assert bad == [], f"PL 1.x gradient clipping signature: {bad}"


def test_no_removed_trainer_kwargs():
    src = (TRAINER_DIR / "train_rpsb_ts1x.py").read_text(encoding="utf-8")
    assert "replace_sampler_ddp" not in src
    assert "use_distributed_sampler=False" in src
    # The single-GPU branch must select a valid PL 2.x strategy, never None.
    assert 'strategy = "auto"' in src

    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Trainer":
            found = True
            for kw in node.keywords:
                # `strategy=strategy` is fine (it resolves to "auto" on the single-GPU
                # branch); the removed PL 1.x kwarg must not appear.
                assert kw.arg != "replace_sampler_ddp", kw.arg
    assert found, "Trainer(...) call not found"
    assert "use_distributed_sampler=False" in src


def test_torch_cross_has_dim():
    src = (REPO_ROOT / "reactot" / "model" / "leftnet.py").read_text(encoding="utf-8")
    assert "torch.cross(" in src
    for line in src.splitlines():
        if "torch.cross(" in line and not line.strip().startswith("#"):
            assert "dim=" in line, line


def test_ase_neb_import_is_guarded():
    """ase >= 3.23 moved ase.neb to ase.mep; the import must fall back."""
    src = (REPO_ROOT / "reactot" / "diffusion" / "_utils.py").read_text(encoding="utf-8")
    assert "from ase.mep import NEB" in src
    assert "except ImportError" in src


# ---------------------------------------------------------------------------
# Packaging / git hygiene (static files)
# ---------------------------------------------------------------------------

def test_pyproject_name_and_versioning_path():
    import tomllib

    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "reactot"
    assert data["tool"]["versioningit"]["write"]["file"] == "reactot/_version.py"
    include = data["tool"]["setuptools"]["packages"]["find"].get("include")
    assert include == ["reactot*"]


def test_gitignore_covers_caches_and_binaries():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for needle in (
        "__pycache__/",
        "*.py[cod]",
        "*.npy",
        "*.npz",
        "*.pkl",
        "*.pt",
        "*.pth",
        "*.h5",
        "checkpoints/",
        "save_model/",
        "sample_traj/",
        "lightning_logs/",
        "wandb/",
        "data/bh_rtp_v1/splits/*.npz",
    ):
        assert needle in text, f"{needle} missing from .gitignore"


def test_no_tracked_pycache_or_egg_info():
    try:
        out = subprocess.check_output(
            ["git", "ls-files"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        )
    except Exception as exc:  # pragma: no cover - git always present in CI
        pytest.skip(f"git not available: {exc}")
    tracked = out.splitlines()
    bad = [p for p in tracked if "__pycache__" in p or p.endswith(".pyc") or ".egg-info/" in p]
    assert bad == [], f"still tracked: {bad}"


# ---------------------------------------------------------------------------
# Import isolation: reactot must import with ipdb absent
# ---------------------------------------------------------------------------

def test_reactot_imports_without_ipdb():
    """Block ipdb (and any transitive debugger) and import the training modules."""
    code = r"""
import builtins, sys
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == "ipdb" or name.startswith("ipdb."):
        raise ImportError("ipdb is blocked for this test")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
sys.modules.pop("ipdb", None)

import reactot
from reactot.trainer.pl_trainer import SBModule, DDPMModule, ConfModule
from reactot.trainer.potential_module import PotentialModule
from reactot.diffusion.en_sb import EnSB
from reactot.diffusion.en_diffusion import EnVariationalDiffusion
from reactot.trainer.ema import EMACallback, ModelEmaV2
print("OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout


def test_no_unconditional_ipdb_import_in_en_sb_and_train_script():
    for rel in ("reactot/diffusion/en_sb.py", "reactot/trainer/train_rpsb_ts1x.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith(("from ipdb", "import ipdb")):
                raise AssertionError(f"unconditional ipdb import in {rel}: {stripped}")
        assert "set_trace" not in src, rel


# ---------------------------------------------------------------------------
# EMA math
# ---------------------------------------------------------------------------

def test_ema_update_formula_matches_standard_ema():
    from reactot.trainer.ema import ModelEmaV2

    decay = 0.999
    model = torch.nn.Linear(4, 2)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.0)

    ema = ModelEmaV2(model, decay=decay)
    # EMA starts as a copy of the initial (zero) weights.
    assert all(torch.allclose(e, torch.zeros_like(e)) for e in ema.module.parameters())

    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)
    ema.update(model)

    for e, m in zip(ema.module.parameters(), model.parameters()):
        expected = decay * torch.zeros_like(e) + (1.0 - decay) * m
        assert torch.allclose(e, expected, atol=1e-6), (e, expected)
        # With decay=0.999 the EMA must move only ~0.1%, not ~99.9%.
        assert torch.all(e.abs() < 0.01)

    # A second update: ema_new = decay * ema_old + (1 - decay) * model
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(3.0)
    prev = [e.clone() for e in ema.module.parameters()]
    ema.update(model)
    for e, p, m in zip(ema.module.parameters(), prev, model.parameters()):
        expected = decay * p + (1.0 - decay) * m
        assert torch.allclose(e, expected, atol=1e-6)


def test_ema_callback_does_not_invert_decay():
    from reactot.trainer.ema import EMACallback

    model = torch.nn.Linear(2, 2)
    cb = EMACallback(model, decay=0.999)
    assert torch.isclose(torch.tensor(cb.decay), torch.tensor(0.999))
    assert torch.isclose(torch.tensor(cb.ema.decay), torch.tensor(0.999))


# ---------------------------------------------------------------------------
# en_diffusion sampling bugs
# ---------------------------------------------------------------------------

def _dummy_diffusion(normalizer, node_nfs=(9, 9, 9)):
    """Lightweight object exposing just what sample_p_xh_given_z0 needs."""
    from reactot.diffusion.en_diffusion import EnVariationalDiffusion

    obj = EnVariationalDiffusion.__new__(EnVariationalDiffusion)
    torch.nn.Module.__init__(obj)
    obj.normalizer = normalizer
    obj.pos_dim = 3
    obj.node_nfs = list(node_nfs)
    obj.pbc = False
    obj.fixed_idx = []
    return obj


def test_sample_p_xh_given_z0_uses_feature_indices_not_fragment_idx():
    """unnormalize() must receive FEATURE_MAPPING indices (0,1,2), not fragment index ii."""
    from reactot.diffusion._normalizer import Normalizer
    from reactot.diffusion.en_diffusion import EnVariationalDiffusion

    pos_dim = 3
    n_atoms = 4
    vocab = 5
    normalizer = Normalizer(
        norm_values=(2.0, 3.0, 4.0), norm_biases=(0.5, 1.0, 2.0), pos_dim=pos_dim
    )
    obj = _dummy_diffusion(normalizer)

    # network output that makes compute_x_pred simple: gamma_0 fixed, alpha/sigma via schedule
    class FakeSchedule:
        def gamma_module(self, t):
            return torch.zeros(t.shape[0], 1)

        def SNR(self, g):
            return torch.full((g.shape[0], 1), 1.0)

        def sigma(self, gamma, target_tensor=None):
            return torch.ones(target_tensor.shape[0], 1)

        def alpha(self, gamma, target_tensor=None):
            return torch.ones(target_tensor.shape[0], 1)

    obj.schedule = FakeSchedule()
    obj.dynamics = lambda **kwargs: ([torch.zeros_like(z) for z in kwargs["xh"]], None)
    obj.sample_normal = lambda mu, sigma, masks, fix_noise=False: mu

    # Normalized-space inputs for 2 fragments; x0_xh = alpha*... - sigma*eps = z0 - net_eps
    z1 = torch.zeros(n_atoms, pos_dim + vocab + 1)
    z1[:, :pos_dim] = 10.0
    z2 = torch.zeros(n_atoms, pos_dim + vocab + 1)
    z2[:, :pos_dim] = 20.0
    # one-hot argmax positions in the categorical block
    z1[0, pos_dim + 1] = 5.0
    z2[0, pos_dim + 2] = 5.0
    # charge values in normalized space
    z1[:, -1] = 3.0
    z2[:, -1] = 5.0

    masks = [torch.zeros(n_atoms, dtype=torch.long), torch.zeros(n_atoms, dtype=torch.long)]
    pos0, cat0, charge0 = EnVariationalDiffusion.sample_p_xh_given_z0(
        obj,
        z0_xh=[z1, z2],
        edge_index=None,
        n_frag_switch=None,
        masks=masks,
        batch_size=2,
    )

    # With feature indices correct, pos uses norm_values[0]=2, bias 0.5:
    # x0 = z - net_eps = 10, so unnormalized = 10*2 + 0.5 = 20.5 (fragment 0)
    assert torch.allclose(pos0[0][:, :pos_dim], torch.full((n_atoms, pos_dim), 20.5))
    assert torch.allclose(pos0[1][:, :pos_dim], torch.full((n_atoms, pos_dim), 40.5))

    # charge uses norm_values[2]=4, bias 2: round(3*4+2)=14 and round(5*4+2)=22
    assert torch.all(charge0[0] == 14), charge0[0][:3]
    assert torch.all(charge0[1] == 22), charge0[1][:3]

    # categorical one-hot argmax must be preserved after unnormalizing with feature index 1
    assert cat0[0].shape == (n_atoms, vocab)
    assert cat0[0][0].argmax().item() == 1
    assert cat0[1][0].argmax().item() == 2
    assert torch.all(cat0[0].sum(dim=1) == 1)


def test_inpaint_does_not_truncate_h0_and_normalizes_xh_fixed():
    """h0 must stay float (no .long() truncation) and xh_fixed must be normalized."""
    from reactot.diffusion._normalizer import Normalizer
    from reactot.diffusion.en_diffusion import EnVariationalDiffusion

    pos_dim = 3
    vocab = 5
    normalizer = Normalizer(
        norm_values=(2.0, 3.0, 4.0), norm_biases=(0.5, 1.0, 2.0), pos_dim=pos_dim
    )
    obj = _dummy_diffusion(normalizer)
    obj.T = 1
    obj.pos_only = True

    # Minimal deterministic schedule: gamma=0 -> alpha=sigma=1, so noised_representation
    # returns alpha*xh + sigma*eps; make eps exactly 0 for the captured xh_fixed calls.
    class FakeSchedule:
        def gamma_module(self, t):
            return torch.zeros(t.shape[0], 1)

        def alpha(self, gamma, target):
            return torch.ones(target.shape[0], 1)

        def sigma(self, gamma, target):
            return torch.ones(target.shape[0], 1)

        def inflate_batch_array(self, arr, target):
            return arr.view((arr.size(0),) + (1,) * (len(target.size()) - 1))

    obj.schedule = FakeSchedule()
    captured = {}

    def fake_sample_p_zs(**kwargs):
        return kwargs["zt_xh"]

    def fake_sample_p_xh_given_z0(**kwargs):
        captured["z0_xh"] = kwargs["z0_xh"]
        # Zero positions keep the post-sample zero-mean assertion trivially satisfied.
        pos = [torch.zeros(_z.shape[0], pos_dim) for _z in kwargs["z0_xh"]]
        cat = [torch.zeros(n_atoms, vocab) for _ in kwargs["z0_xh"]]
        charge = [torch.zeros(n_atoms, 1) for _ in kwargs["z0_xh"]]
        return pos, cat, charge

    def fake_noised(xh, masks, gamma):
        # Emulate z_s = alpha*xh + sigma*eps with eps = 0 (alpha = sigma = 1).
        return [t.clone() for t in xh], None

    obj.sample_p_zs_given_zt = fake_sample_p_zs
    obj.sample_p_xh_given_z0 = fake_sample_p_xh_given_z0
    obj.sample_p_zt_given_zs = lambda *a, **k: None
    obj.noised_representation = fake_noised

    n_atoms = 3
    # Non-integer charge to detect .long() truncation.
    xh_fixed = [
        torch.zeros(n_atoms, pos_dim + vocab + 1),
        torch.zeros(n_atoms, pos_dim + vocab + 1),
    ]
    raw_h = []
    for t in xh_fixed:
        t[:, :pos_dim] = torch.randn(n_atoms, pos_dim)
        t[:, :pos_dim] -= t[:, :pos_dim].mean(dim=0)  # already centered so mean removal is a no-op
        t[:, pos_dim + 4] = 1.0  # one-hot on atom class 4
        t[:, -1] = 2.5  # non-integer, would be truncated to 2 by .long()
        raw_h.append(t[:, pos_dim:].clone())

    expected_h = [
        torch.cat(
            [
                (raw[:, :-1] - 1.0) / 3.0,  # one_hot: (x - bias 1.0) / norm 3.0
                (raw[:, -1:] - 2.0) / 4.0,  # charge: (x - bias 2.0) / norm 4.0
            ],
            dim=1,
        )
        for raw in raw_h
    ]

    out_samples, _ = EnVariationalDiffusion.inpaint(
        obj,
        n_samples=1,
        fragments_nodes=[torch.tensor([n_atoms]), torch.tensor([n_atoms])],
        conditions=None,
        return_frames=1,
        resamplings=1,
        jump_length=1,
        timesteps=1,
        xh_fixed=xh_fixed,
        frag_fixed=[0, 1],
    )

    # xh_fixed was normalized in place: charge -> (2.5 - 2) / 4 = 0.125
    assert torch.allclose(xh_fixed[0][:, -1], torch.full((n_atoms,), 0.125))
    assert torch.allclose(xh_fixed[1][:, -1], torch.full((n_atoms,), 0.125))
    # categorical block normalized: (1.0 - 1.0) / 3 = 0 at the one-hot slot
    assert torch.allclose(xh_fixed[0][:, pos_dim + 4], torch.zeros(n_atoms))
    # z0_xh fed to the network kept the normalized (non-truncated) charge
    assert torch.allclose(captured["z0_xh"][0][:, -1], torch.full((n_atoms,), 0.125))
    # returned h channels are un-normalized back to the raw (float) values
    for ii in range(2):
        assert torch.allclose(out_samples[0][ii][:, pos_dim:], raw_h[ii], atol=1e-5)
        assert torch.allclose(out_samples[0][ii][:, pos_dim:], expected_h[ii] * torch.tensor(
            [3.0] * vocab + [4.0]
        ) + torch.tensor([1.0] * vocab + [2.0]), atol=1e-5)


# ---------------------------------------------------------------------------
# PL 2.4.0 hook compliance (runtime, if PL is installed)
# ---------------------------------------------------------------------------

def test_pl2_hooks_signatures_runtime():
    pl = pytest.importorskip("pytorch_lightning")
    if not pl.__version__.startswith("2."):
        pytest.skip(f"pytorch-lightning {pl.__version__} is not 2.x")

    from reactot.trainer.pl_trainer import SBModule, DDPMModule, ConfModule
    from reactot.trainer.potential_module import PotentialModule

    for cls in (SBModule, DDPMModule, ConfModule, PotentialModule):
        assert not hasattr(cls, "validation_epoch_end")
        assert not hasattr(cls, "training_epoch_end")
        assert hasattr(cls, "on_validation_epoch_end")
        sig = inspect.signature(cls.configure_gradient_clipping)
        params = list(sig.parameters)
        assert "optimizer_idx" not in params, (cls, params)
        assert params[:2] == ["self", "optimizer"], (cls, params)

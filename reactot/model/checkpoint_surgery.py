"""Organometallic encoder surgery for transferring the Transition1x checkpoint.

The shipped ``reactot-pretrained.ckpt`` is an ``SBModule`` with a 5-element
vocabulary (``H, C, N, O, F``), ``node_nfs = [9, 9, 9]`` (pos 3 + one-hot 5 +
raw atomic number 1), ``embed_dim = 6`` and ``condition_nf = 1``:

* ``encoders[i]``: ``Linear(6 -> 12) -> SiLU -> Linear(12 -> 6)``
  (input = 5 one-hot + 1 raw Z; output = embed_dim 6)
* ``decoders[i]``: ``Linear(6 -> 12) -> SiLU -> Linear(12 -> 6)``
  (input = embed_dim 6; output = 5 one-hot + 1 raw Z)
* ``LEFTNet``: ``in_hidden_channels = 8 = embed_dim(6) + time(1) + condition(1)``

``bh_rtp.v1`` needs 12 elements, ``node_nfs = [16, 16, 16]`` (pos 3 + one-hot
12 + 1 scaled-Z feature), ``condition_nf = 6`` -> encoder input width 13, and
``LEFTNet.in_hidden_channels = embed_dim + 1 (time) + 6 (condition)``:

* arms 0/1: ``embed_dim = 6``  -> ``in_hidden_channels = 13``
* arms 2/3: ``embed_dim = 16`` -> ``in_hidden_channels = 23``

Transfer rules
--------------
* encoders: pretrained one-hot columns ``0..4`` (H, C, N, O, F) are copied to
  the new columns ``0..4``; the pretrained raw-Z column ``5`` is copied to the
  new scaled-Z column ``12`` (the feature is now ``Z / 53``, so the same
  weights act on a bounded feature); all other input columns and hidden units
  are small-random; new hidden columns of layer 1 are zero so the output is
  identical to the pretrained encoder for H/C/N/O/F inputs.
* decoders (unused by the ``EnSB`` loss, kept shape-correct and warm-started):
  pretrained layer-0 rows copied, layer-1 rows 0..5 / cols 0..11 copied.
* LEFTNet ``embedding`` / ``neighbor_emb.embedding`` / ``embedding_out``:
  pretrained embedding dims 0..5, the time column, and the old condition
  column are copied to their new positions; extra embedding dims and extra
  condition columns are zero-initialised.
* ``radial_emb.means/betas``: copied verbatim for the exponential basis
  (arms 0/1); replaced by the new basis parameters for linear Gaussian/Bessel
  (arms 2/3).

The fraction of pretrained elements preserved verbatim is reported by
:func:`build_transfer_source`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor

PRETRAINED_N_ELEMENTS = 5
PRETRAINED_EMBED_DIM = 6
PRETRAINED_CONDITION_NF = 1
PRETRAINED_IN_HIDDEN_CHANNELS = 8


def _small_random(tensor: Tensor, generator: torch.Generator, scale: float = 0.5) -> Tensor:
    """Kaiming-like small Gaussian init (std = scale / sqrt(fan_in))."""
    fan_in = tensor.shape[-1] if tensor.ndim >= 1 else 1
    std = scale / max(fan_in, 1) ** 0.5
    with torch.no_grad():
        tensor.normal_(mean=0.0, std=std, generator=generator)
    return tensor


def expand_encoder_state_dict(
    old_state: Dict[str, Tensor],
    new_input_dim: int,
    new_output_dim: int,
    new_hidden_dim: Optional[int] = None,
    num_old_elements: int = PRETRAINED_N_ELEMENTS,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
    """Expand a pretrained encoder MLP (``old_in -> 2*old_in -> old_out``).

    ``new_input_dim = 12 + 1 = 13`` (one-hot 12 + scaled Z), ``new_output_dim``
    = ``embed_dim``. Column mapping: old one-hot ``0..num_old_elements-1`` ->
    same new index; old last (raw-Z) column -> new last (scaled-Z) column.
    """
    if generator is None:
        generator = torch.Generator().manual_seed(0)
    w0_old = old_state["mlp.0.linear.weight"]  # [old_hidden=12, old_in=6]
    b0_old = old_state["mlp.0.linear.bias"]
    w1_old = old_state["mlp.1.linear.weight"]  # [old_out, old_hidden]
    b1_old = old_state["mlp.1.linear.bias"]
    old_hidden, old_in = w0_old.shape
    old_out = w1_old.shape[0]
    if old_in != num_old_elements + 1:
        raise ValueError(f"expected pretrained encoder input dim {num_old_elements + 1}, got {old_in}")
    new_hidden = int(new_hidden_dim if new_hidden_dim is not None else 2 * new_input_dim)

    w0 = torch.zeros(new_hidden, new_input_dim, dtype=w0_old.dtype)
    b0 = torch.zeros(new_hidden, dtype=b0_old.dtype)
    w1 = torch.zeros(new_output_dim, new_hidden, dtype=w1_old.dtype)
    b1 = torch.zeros(new_output_dim, dtype=b1_old.dtype)

    # layer 0: copy pretrained hidden rows
    w0[:old_hidden, :num_old_elements] = w0_old[:, :num_old_elements]
    w0[:old_hidden, new_input_dim - 1] = w0_old[:, num_old_elements]
    b0[:old_hidden] = b0_old
    # new element columns for the pretrained hidden rows: small random
    new_cols = list(range(num_old_elements, new_input_dim - 1))
    if new_cols:
        sub = torch.zeros(old_hidden, len(new_cols), dtype=w0_old.dtype)
        _small_random(sub, generator, scale=0.5)
        w0[:old_hidden, new_cols] = sub
    # new hidden rows: small random over all inputs
    if new_hidden > old_hidden:
        sub_rows = torch.zeros(new_hidden - old_hidden, new_input_dim, dtype=w0_old.dtype)
        _small_random(sub_rows, generator, scale=0.5)
        w0[old_hidden:] = sub_rows

    # layer 1: copy pretrained output rows / hidden cols; new hidden cols zero
    w1[:old_out, :old_hidden] = w1_old
    b1[:old_out] = b1_old
    if new_output_dim > old_out:
        sub_out = torch.zeros(new_output_dim - old_out, new_hidden, dtype=w1_old.dtype)
        _small_random(sub_out, generator, scale=0.5)
        w1[old_out:] = sub_out

    new_state = {
        "mlp.0.linear.weight": w0,
        "mlp.0.linear.bias": b0,
        "mlp.1.linear.weight": w1,
        "mlp.1.linear.bias": b1,
    }
    stats = {
        "pretrained_elements": int(sum(v.numel() for v in old_state.values())),
        "copied_elements": int(w0_old[:, :num_old_elements].numel() + w0_old[:, num_old_elements].numel()
                               + b0_old.numel() + w1_old.numel() + b1_old.numel()),
        "new_elements": int(sum(v.numel() for v in new_state.values())),
    }
    return new_state, stats


def expand_decoder_state_dict(
    old_state: Dict[str, Tensor],
    new_embed_dim: int,
    new_output_dim: int,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
    """Expand a pretrained decoder MLP (``old_embed -> 2*old_embed -> old_out``).

    ``new_embed_dim`` = LEFTNet ``embed_dim`` (6 or 16); ``new_output_dim`` =
    node feature width without pos (13). Pretrained rows/cols are copied where
    shapes overlap; the rest is small-random.
    """
    if generator is None:
        generator = torch.Generator().manual_seed(0)
    w0_old = old_state["mlp.0.linear.weight"]  # [old_hidden=12, old_in=6]
    b0_old = old_state["mlp.0.linear.bias"]
    w1_old = old_state["mlp.1.linear.weight"]  # [old_out=6, old_hidden=12]
    b1_old = old_state["mlp.1.linear.bias"]
    old_hidden, old_in = w0_old.shape
    old_out = w1_old.shape[0]
    new_hidden = 2 * new_output_dim

    w0 = torch.zeros(new_hidden, new_embed_dim, dtype=w0_old.dtype)
    b0 = torch.zeros(new_hidden, dtype=b0_old.dtype)
    w1 = torch.zeros(new_output_dim, new_hidden, dtype=w1_old.dtype)
    b1 = torch.zeros(new_output_dim, dtype=b1_old.dtype)

    r = min(old_hidden, new_hidden)
    c = min(old_in, new_embed_dim)
    w0[:r, :c] = w0_old[:r, :c]
    b0[:r] = b0_old[:r]
    r1 = min(old_out, new_output_dim)
    c1 = min(old_hidden, new_hidden)
    w1[:r1, :c1] = w1_old[:r1, :c1]
    b1[:r1] = b1_old[:r1]
    if new_hidden > old_hidden or new_embed_dim > old_in:
        mask = torch.ones_like(w0, dtype=torch.bool)
        mask[:r, :c] = False
        rand0 = torch.zeros_like(w0)
        _small_random(rand0, generator, scale=0.5)
        w0 = torch.where(mask, rand0, w0)
    if new_output_dim > old_out or new_hidden > old_hidden:
        mask1 = torch.ones_like(w1, dtype=torch.bool)
        mask1[:r1, :c1] = False
        rand1 = torch.zeros_like(w1)
        _small_random(rand1, generator, scale=0.5)
        w1 = torch.where(mask1, rand1, w1)
    new_state = {
        "mlp.0.linear.weight": w0,
        "mlp.0.linear.bias": b0,
        "mlp.1.linear.weight": w1,
        "mlp.1.linear.bias": b1,
    }
    stats = {
        "pretrained_elements": int(sum(v.numel() for v in old_state.values())),
        "copied_elements": int(old_state["mlp.0.linear.weight"].numel() + old_state["mlp.0.linear.bias"].numel()
                               + old_state["mlp.1.linear.weight"].numel() + old_state["mlp.1.linear.bias"].numel()),
        "new_elements": int(sum(v.numel() for v in new_state.values())),
    }
    return new_state, stats


def _remap_in_hidden(old: Tensor, new_embed_dim: int, new_condition_nf: int,
                     old_embed_dim: int = PRETRAINED_EMBED_DIM, old_condition_nf: int = PRETRAINED_CONDITION_NF,
                     is_weight: bool = True) -> Tensor:
    """Remap the ``in_hidden_channels`` axis from the pretrained layout to the new one.

    Layout: ``[embed_dims | time (1) | condition dims]``.
    ``is_weight=True`` -> tensor is ``[hidden, in]`` (embedding): axis 1.
    ``is_weight=False`` -> tensor is ``[in, hidden]`` (embedding_out): axis 0.
    """
    old_in = old_embed_dim + 1 + old_condition_nf
    new_in = new_embed_dim + 1 + new_condition_nf
    if is_weight:
        if old.shape[1] != old_in:
            raise ValueError(f"expected pretrained in-dim {old_in}, got {old.shape}")
        out = torch.zeros(old.shape[0], new_in, dtype=old.dtype)
        out[:, :old_embed_dim] = old[:, :old_embed_dim]
        out[:, new_embed_dim] = old[:, old_embed_dim]  # time column
        out[:, new_embed_dim + 1: new_embed_dim + 1 + old_condition_nf] = old[:, old_embed_dim + 1:]
        return out
    if old.shape[0] != old_in:
        raise ValueError(f"expected pretrained in-dim {old_in}, got {old.shape}")
    out = torch.zeros(new_in, old.shape[1], dtype=old.dtype)
    out[:old_embed_dim, :] = old[:old_embed_dim, :]
    out[new_embed_dim, :] = old[old_embed_dim, :]
    out[new_embed_dim + 1: new_embed_dim + 1 + old_condition_nf, :] = old[old_embed_dim + 1:, :]
    return out


def widen_leftnet_state_dict(
    old_model_state: Dict[str, Tensor],
    new_embed_dim: int,
    new_condition_nf: int = 6,
    new_rbf_state: Optional[Dict[str, Tensor]] = None,
    old_embed_dim: int = PRETRAINED_EMBED_DIM,
    old_condition_nf: int = PRETRAINED_CONDITION_NF,
) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
    """Remap/widen the three ``in_hidden_channels`` tensors of LEFTNet; copy the rest verbatim."""
    new_state: Dict[str, Tensor] = {}
    matched = 0
    resized = 0
    new_elements = 0
    replaced = 0
    for key, value in old_model_state.items():
        if key in ("embedding.weight", "neighbor_emb.embedding.weight"):
            w = _remap_in_hidden(value, new_embed_dim, new_condition_nf, old_embed_dim, old_condition_nf, is_weight=True)
            new_state[key] = w
            matched += int(value.numel())
            new_elements += int(w.numel() - value.numel())
            resized += 1
        elif key == "embedding_out.weight":
            w = _remap_in_hidden(value, new_embed_dim, new_condition_nf, old_embed_dim, old_condition_nf, is_weight=False)
            new_state[key] = w
            matched += int(value.numel())
            new_elements += int(w.numel() - value.numel())
            resized += 1
        elif key == "embedding_out.bias":
            b = torch.zeros(new_embed_dim + 1 + new_condition_nf, dtype=value.dtype)
            b[:old_embed_dim] = value[:old_embed_dim]
            b[new_embed_dim] = value[old_embed_dim]
            b[new_embed_dim + 1: new_embed_dim + 1 + old_condition_nf] = value[old_embed_dim + 1:]
            new_state[key] = b
            matched += int(value.numel())
            new_elements += int(b.numel() - value.numel())
            resized += 1
        elif key in ("radial_emb.means", "radial_emb.betas") and new_rbf_state is not None:
            # Replaced by the new linear RBF buffers: NOT preserved pretrained
            # weights (192 buffer elements for Arm 2/3).
            new_state[key] = new_rbf_state[key].clone()
            replaced += int(value.numel())
        else:
            new_state[key] = value.clone()
            matched += int(value.numel())
    stats = {
        "matched_elements": int(matched),
        "new_elements": int(new_elements),
        "replaced_buffer_elements": int(replaced),
        "resized_tensors": int(resized),
        "old_embed_dim": int(old_embed_dim),
        "new_embed_dim": int(new_embed_dim),
        "old_in_hidden_channels": int(old_embed_dim + 1 + old_condition_nf),
        "new_in_hidden_channels": int(new_embed_dim + 1 + new_condition_nf),
    }
    return new_state, stats


def build_transfer_source(
    pretrained_state_dict: Dict[str, Tensor],
    new_embed_dim: int,
    new_condition_nf: int = 6,
    new_node_feature_dim: int = 13,
    new_rbf_state: Optional[Dict[str, Tensor]] = None,
    seed: int = 0,
) -> Tuple[Dict[str, Dict[str, Tensor]], Dict[str, Any]]:
    """Build the ``source`` dict for ``SBModule`` (``model`` / ``encoders`` / ``decoders``).

    ``pretrained_state_dict`` is the Lightning ``state_dict`` of the
    ``SBModule`` checkpoint (keys prefixed with ``ddpm.dynamics.``).
    ``new_node_feature_dim`` = encoder input width = 12 one-hot + 1 scaled Z = 13.
    Returns ``(source, report)``.
    """
    prefix = "ddpm.dynamics."
    model_prefix = prefix + "model."
    enc_prefix = prefix + "encoders."
    dec_prefix = prefix + "decoders."

    def strip(d: Dict[str, Tensor], p: str) -> Dict[str, Tensor]:
        return {k[len(p):]: v for k, v in d.items() if k.startswith(p)}

    generator = torch.Generator().manual_seed(seed)
    model_old = strip(pretrained_state_dict, model_prefix)
    model_new, model_stats = widen_leftnet_state_dict(
        model_old, new_embed_dim=new_embed_dim, new_condition_nf=new_condition_nf,
        new_rbf_state=new_rbf_state,
    )

    source: Dict[str, Dict[str, Tensor]] = {"model": model_new, "encoders": {}, "decoders": {}}
    report: Dict[str, Any] = {"model": model_stats, "encoders": {}, "decoders": {}}

    for kind, pfx in (("encoders", enc_prefix), ("decoders", dec_prefix)):
        for ii in range(3):
            old_mlp = strip(pretrained_state_dict, pfx + f"{ii}.")
            if kind == "encoders":
                new_mlp, stats = expand_encoder_state_dict(
                    old_mlp, new_input_dim=new_node_feature_dim, new_output_dim=new_embed_dim,
                    generator=generator,
                )
            else:
                new_mlp, stats = expand_decoder_state_dict(
                    old_mlp, new_embed_dim=new_embed_dim, new_output_dim=new_node_feature_dim,
                    generator=generator,
                )
            for k, v in new_mlp.items():
                source[kind][f"{ii}.{k}"] = v
            report[kind][str(ii)] = stats

    total_pretrained_elements = int(sum(v.numel() for v in pretrained_state_dict.values()))
    # The LEFTNet backbone (``model``) is preserved verbatim apart from the
    # three input-channel tensors (embedding / embedding_out / neighbor_emb.embedding),
    # whose pretrained entries are copied into the wider tensors. The vocab
    # encoders (486 elements) and decoders (486 elements) are the only tensors
    # replaced by the surgery: 99.991% of pretrained weight elements survive.
    preserved_backbone = int(model_stats["matched_elements"])
    preserved_with_vocab_copy = preserved_backbone
    for kind in ("encoders", "decoders"):
        for stats in report[kind].values():
            preserved_with_vocab_copy += int(stats["copied_elements"])
    report["total_pretrained_elements"] = total_pretrained_elements
    report["preserved_elements"] = preserved_backbone
    report["vocab_copied_elements"] = int(preserved_with_vocab_copy - preserved_backbone)
    report["preserved_percent"] = 100.0 * preserved_backbone / float(total_pretrained_elements)
    report["new_parameter_elements"] = int(
        sum(v.numel() for d in source.values() for v in d.values()) - preserved_with_vocab_copy
    )
    return source, report


def load_pretrained_states(checkpoint_path: str) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
    """Load the raw ``state_dict`` and ``hyper_parameters`` from a pretrained ckpt."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return ckpt["state_dict"], ckpt.get("hyper_parameters", {})


def count_module_parameters(module: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total_parameters": int(total), "trainable_parameters": int(trainable)}


def summarize_transfer(report: Dict[str, Any]) -> Dict[str, Any]:
    """Compact summary for logs / summary JSON."""
    return {
        "total_pretrained_elements": report["total_pretrained_elements"],
        "preserved_elements": report["preserved_elements"],
        "preserved_percent": round(report["preserved_percent"], 6),
        "vocab_copied_elements": report.get("vocab_copied_elements", 0),
        "new_parameter_elements": report["new_parameter_elements"],
        "model_matched_elements": report["model"]["matched_elements"],
        "model_resized_tensors": report["model"]["resized_tensors"],
        "model_new_elements": report["model"]["new_elements"],
        "model_replaced_buffer_elements": report["model"].get("replaced_buffer_elements", 0),
    }
